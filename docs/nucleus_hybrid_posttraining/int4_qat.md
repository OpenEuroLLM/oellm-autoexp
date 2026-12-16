# INT4 / Q4 degradation of the ambitious model and QAT

Written 2026-12-11. User: "check the degradation of INT4 -- note we cannot leverage the speedup but QAT might
be important here." Users run the model at Q4 on consumer hardware (llama.cpp, [`llama_cpp.md`](llama_cpp.md));
the production target is to beat Qwen3.5-35B-A3B at Q4.

## 0. Summary

- **Q4 costs the 84B +0.0073 nats (0.73 %) at llama.cpp Q4_K_M** (base `ambitious_v4b_fork_bg_fp8_105000`, 61k held-out
  tokens, full depth, measured, §2). KL(bf16 ‖ Q4_K_M) 0.0095, top-1 agreement 95.3 %. Q8_0 is free (+0.0000).
- **Two thirds of that gap is the dense 2.45 B parameters, not the 81.5 B expert parameters:** experts alone
  +0.0028, dense alone +0.0048 (attention +0.0017 from only 0.31 B params, CKDA +0.0015, shared experts +0.0006,
  embedding + head +0.0005, Engram ±0).
- **Cheapest fix, no training: ship experts Q4_K_M and every other matrix Q8_0** (`llama-quantize --tensor-type`):
  +0.0033 instead of +0.0073 (55 % of the gap gone) for ~+1 GB. This is the release recipe:
  `scripts/llamacpp/quantize_ship.sh` (Engram Q4_0; ~97 GB / 90 GiB for the 84B; exact invocation and tiny-model
  check in `llama_cpp.md` §3).
- **QAT** (implemented and tested, §3) then only has the experts' +0.003 left to win. It halves a model's own Q4 gap
  (tiny test −53 %, s3 −40 %), but costs about as much bf16 quality: the deployed Q4 loss moved by −0.0005 (tiny,
  worse) to +0.0009 (s3, better). Expected value on the 84B ≲ 0.001 nats for ~1-4 % step time while active.
  Recommendation (§5): **do not enable QAT by default**; ship the Q8_0-dense recipe. If wanted, run it as a paired
  A/B over the last ~10 % of the anneal and keep it only if the Q4 loss of the exported model improves; not during RL.
- Engram tables: Q4_0, Q5_0 (Q4_K_M's fallback) and Q8_0 give the same loss (+0.0073 / +0.0073 / +0.0072): use **Q4_0**
  (−10 GB vs Q5_0) or even look at 3 bits.
- Per-format, experts only: Q4_K_M +0.0028 < Q4_K +0.0035 ≈ asym32 RTN +0.0037 < Q4_0 +0.0044 < sym-g128 RTN +0.0074
  (the W4A16 / int4-gather format is 2.6x worse than Q4_K_M).


## 1. What was built

| piece | file | what it does |
|---|---|---|
| fake-quant formats | `submodules/Megatron-LM/megatron/core/quantization/int4_fake_quant.py` | torch references of the llama.cpp quantizers Q4_K, Q6_K, Q4_0, Q5_0, Q8_0 (ported operation by operation from `ggml-quants.c`, no imatrix) and INT4 RTN (`sym<g>`, `asym<g>`); a Triton Q4_K kernel that fake-quantizes any set of 256-element super-blocks of a flat buffer in one launch; the llama.cpp Q4_K_M per-tensor recipe (`use_more_bits`); the QAT state |
| QAT in Megatron-FSDP | `megatron_fsdp/param_and_grad_buffer.py` (`_qat_plan`, `_qat_apply`, `_qat_unsharded`) | after every parameter all-gather of a bucket holding QAT targets, the targets are fake-quantized in place in the gathered bucket, on the all-gather stream |
| flags | `megatron/training/arguments.py`, `training.py` | `--qat-format`, `--qat-targets`, `--qat-start-iter`, `--qat-q6k-tensors` (mirror files regenerated) |
| tests | `tests/unit/quant/test_int4_fake_quant.py` | formats vs llama.cpp's own `ggml_quantize_chunk` + `to_float` (ctypes on the local build), Triton vs torch, recipe / target selection |
| 84B degradation | `scripts/posttrain/quant/q4_eval_84b.py`, `login_q4_eval.sh` | full-depth layer-streamed forward of the real 84B export on one login-node H100, all quantization variants at once |
| tiny QAT test | `scripts/posttrain/quant/qat_tiny.sh` | base -> {bf16, QAT} arms -> bf16 / Q4 evals on two login-node H100s |
| overhead bench | `scripts/posttrain/quant/bench_fake_quant.py` | ms per expert bucket at the 84B shapes |

## 2. Degradation of the real 84B (measured 2026-12-11)

**Method** (`q4_eval_84b.py`, one MN5 login H100, ~17 min per run; layer-streamed so it needs neither the 232 GB in
GPU memory nor a node):
- Data: 6 rows x 2048 tokens from each fixed validation set (web_en, multilingual, code, math, reasoning; v8ml-valid,
  BOS + documents from a seeded order, each row starting at a document) = 61,410 scored tokens. Context 2048 is below
  the page-sparse threshold (2,624), so dense attention = the trained sparse attention.
- The HF export's own layer modules (`modeling_oellm_ambitious`, fast kernels) run layer by layer. Every variant has
  its own residual streams; each layer's weights are loaded once and fake-quantized per variant with the
  `int4_fake_quant` torch references / CUDA kernel of llama.cpp's quantizers (no imatrix), on the rows exactly as
  llama.cpp stores them (blocks along K). The base is the export itself (fp8 experts dequantized exactly as Megatron
  trains them).
- The Engram layers use only the ~985k table rows the tokens hash to (a compact table, read sequentially from the
  80 GB tensor in ~17 s per layer).
- Q4_K_M = llama.cpp's rules for this model (`llama-quant.cpp`, n_expert = 360): Q4_K everywhere, ffn_down
  (routed + shared) of the `use_more_bits` layers (n_ffn_down = 96: blocks < 12, ≥ 84, and every third) as Q6_K,
  attn_v of the 3rd / 6th attention layer Q6_K, output Q6_K, rows not a multiple of 256 fall back to Q5_0, Engram
  tables Q5_0. Dequantized values are rounded to bf16 for the GEMMs (≤ 0.4 % of a Q4 step).
- Paired: ΔNLL is per sequence against the base on the same tokens; ± is its standard error over the 30 sequences.

| variant | ΔNLL (± se) | KL(base‖v) | top-1 = base | Δ code | Δ math | Δ multiling. | Δ reasoning | Δ web_en |
|---|---|---|---|---|---|---|---|---|
| base (NLL 0.9975) | 0 | 0 | 100 % | | | | | |
| experts Q4_K_M | +0.0028 ± 0.0005 | 0.0038 | 97.1 % | +0.0021 | +0.0023 | +0.0037 | +0.0020 | +0.0042 |
| experts Q4_K_M, Q6_K tensors left bf16 | +0.0029 ± 0.0005 | 0.0038 | 97.1 % | | | | | |
| experts Q4_K | +0.0035 ± 0.0005 | 0.0044 | 96.9 % | +0.0021 | +0.0027 | +0.0044 | +0.0027 | +0.0054 |
| experts asym INT4 g32 (RTN) | +0.0037 ± 0.0006 | 0.0049 | 96.9 % | | | | | |
| experts Q4_0 | +0.0044 ± 0.0007 | 0.0058 | 97.0 % | | | | | |
| experts sym INT4 g128 (RTN, W4A16 format) | +0.0074 ± 0.0011 | 0.0102 | 95.7 % | | | | | |
| experts Q8_0 | +0.0002 ± 0.0001 | 0.0008 | 98.8 % | | | | | |
| dense Q4_K_M (all but experts) | +0.0048 ± 0.0008 | 0.0071 | 95.8 % | +0.0015 | +0.0035 | +0.0064 | +0.0060 | +0.0066 |
| ↳ attention + V layers | +0.0017 ± 0.0005 | 0.0035 | 97.7 % | | | | | |
| ↳ CKDA | +0.0015 ± 0.0004 | 0.0034 | 97.5 % | | | | | |
| ↳ shared experts | +0.0006 ± 0.0003 | 0.0019 | 97.8 % | | | | | |
| ↳ embedding + head | +0.0005 ± 0.0002 | 0.0013 | 97.5 % | | | | | |
| ↳ Engram projections + tables | −0.0001 ± 0.0002 | 0.0012 | 98.6 % | | | | | |
| **full Q4_K_M** (llama.cpp default) | **+0.0073 ± 0.0010** | 0.0095 | 95.3 % | +0.0037 | +0.0052 | +0.0099 | +0.0076 | +0.0100 |
| full Q4_K_M, Engram Q8_0 | +0.0072 ± 0.0010 | 0.0094 | 95.4 % | | | | | |
| full Q4_K_M, Engram Q4_0 | +0.0073 ± 0.0011 | 0.0097 | 95.3 % | | | | | |
| **experts Q4_K_M + rest Q8_0 + Engram Q5_0** | **+0.0033 ± 0.0006** | 0.0041 | 96.9 % | +0.0020 | +0.0032 | +0.0043 | +0.0023 | +0.0048 |
| everything Q8_0 | +0.0000 ± 0.0002 | 0.0009 | 98.2 % | | | | | |

Isolated relative error of a layer's mixer output (base input, first 12k tokens; mean over layers): MoE with
Q4_K_M experts 6.9 % (Q4_K 7.8 %, sym-g128 13.3 %, Q8_0 0.8 %), attention at Q4_K_M 14.2 %, CKDA 8.3 %, MoE layer
with only the shared expert quantized 3.2 %. The residual streams' relative error stays at 2.6 % (experts) / 5.3 %
(full) from the first layers to the last: errors do not compound with depth.

Reading:
- **The gap is small** for a 4.8 bpw model: 0.73 % NLL, larger on web_en / multilingual (+0.010) than on code (+0.004).
  For reference, the fp8 expert gather the model was trained with cost +0.003-0.005 when introduced.
- **Attention is the most sensitive per parameter** (14 % layer error; 6 attention + 6 V layers with 16x256 heads,
  the GQA K/V of 2 heads): +0.0017 from 0.31 B parameters. CKDA next. Both are tiny in bytes.
- The Q6_K exceptions of Q4_K_M (half the expert ffn_down tensors) buy only 0.0007 over plain Q4_K; skipping them in
  QAT (keeping those tensors unquantized) changes nothing (+0.0029 vs +0.0028).
- sym-g128 (the existing `fsdp_param_gather_format int4` and the cute_kernels W4A16 layout) is twice as bad as
  Q4_K: groups of 32 with a min matter for 768-wide experts. QAT should target Q4_K, not g128.
- Caveats: 61k tokens of base-model text (no chat / reasoning traces), one checkpoint (105k, pre-anneal); no imatrix
  (community GGUFs use one: typically better than these numbers); ΔNLL on text, not benchmark accuracy.

Rerun: `bash scripts/posttrain/quant/login_q4_eval.sh <work> <gpu> [export]` from an MN5 snapshot
(`Q4_VARIANTS=a,b,...` for a subset). Results: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/int4qat/q4eval{,2}/report.json`.

## 3. QAT implementation

**Format choice: exact llama.cpp Q4_K (`--qat-format q4_k_m`).** The deployment is llama.cpp Q4_K_M, whose quantizer is
deterministic given the weights (no imatrix): fake-quantizing with the same algorithm means the trained forward and
the shipped GGUF see the same numbers. A simpler stand-in (asym g32 min/max) quantizes differently (its own grid,
no 6-bit scale quantization, no weighted search) and was also measurably worse as PTQ (+0.0037 vs +0.0035 for the
same 4.5 bpw budget, §2). The port was checked against llama.cpp's own `ggml_quantize_chunk` + `to_float`:
identical except on 0.5 % (Q4_K) / 0.6 % (Q6_K) of the elements, where C's sequential fp32 sums break a near-tie of
the 21-candidate search differently (llama.cpp builds with and without FMA contraction disagree on such ties too);
the MSE is equal to 0.5 %. Q4_0 / Q5_0 / Q8_0 match exactly. The format list also has Q6_K, Q4_0, Q5_0, Q8_0 and
INT4 RTN (`sym<g>` / `asym<g>`).

**Where:** Megatron-FSDP all-gathers each FSDP unit's weights before its forward and again before its backward
(`optim_grads_params`). With `--qat-format`, a bucket that holds target weights is gathered on the all-gather stream
and the targets are then fake-quantized in place in the gathered bucket (one CUDA launch per bucket over a cached
list of 256-element super-block offsets), before the event the compute stream waits on. So:
- forward and backward GEMMs (incl. full-recompute) use the quantized weights;
- the weight gradient flows to the fp32 main weights unchanged (straight-through estimator); the optimizer (MuOwn,
  Adam), checkpoints, HF export and weight sync see normal high-precision weights;
- it composes with `--fsdp-fp8-param-gather experts` (fake quantization after the FP8 dequantization, i.e. of the
  FP8-gathered values, which is also what the fp8 HF export -> GGUF conversion quantizes) and with EP (expert buckets
  are gathered over the expert-data-parallel group; every rank gets the same bytes and the same result);
- a bucket that is not sharded (DP-shard group of one) has no gather: its targets are fake-quantized in place once
  per step, after `copy_main_weights_to_model_weights`;
- `--qat-start-iter N`: the forward of iteration N is the first quantized one (the gathers after the optimizer step of
  N-1 already are, the iteration counter is advanced there).

**Flags:** `--qat-format {none,q4_k_m,q4_k,q6_k,q4_0,q5_0,q8_0,sym<g>,asym<g>}`, `--qat-targets {experts,shared_experts,
attention,dense_mlp}` (default experts), `--qat-start-iter`, `--qat-q6k-tensors {skip,q6_k,q4_k}` (the Q4_K_M tensors
llama.cpp stores as Q6_K; default skip, justified by §2). CKDA, embedding and head targets are not wired: the
recommendation is to ship those at Q8_0 instead. `QAT_CHECK=1` prints a one-time comparison of the in-bucket result
with the torch reference.

**Kernel cost (H100, one 84B expert bucket = 425 M bf16 elements = 1.70 B / EP 4):** CUDA kernel (one thread per
32-element sub-block, ggml's C code compiled with `-fmad=false`, first use compiles it via `torch.utils.cpp_extension`,
~100 s once per `TORCH_EXTENSIONS_DIR`) 14.4 ms (v1), **6.8 ms** (v2, the candidate grid kept in registers; 251 GB/s effective); the Triton version 32 ms (cross-lane reductions
dominate); asym32 / sym128 torch references 27 / 19 ms. The 84B main-run layout (EP 4, 1 microbatch per rank per step,
full recompute) gathers the experts 2 x 48 times per step: **~0.65 s** per step on the all-gather stream, against
~15-20 s steps at 64k, i.e. up to ~3-4 % if it does not overlap (it runs on the all-gather side stream, so
partly hidden). The earlier `fsdp_param_gather_format int4` measured +0.4 % but quantizes contiguous 128-element chunks of
the flat shard (sym-g128, not aligned to rows), the 2x-worse format of §2.

**Tiny QAT test (measured 2026-12-12, `qat_tiny.sh`, two login H100s).** The post-training tiny model at Q4_K-able
widths (16 layers `*ENLELVE*ELNELVE`, hidden 512, 16 experts x 512, top-2, shared expert 512, mHC, CKDA, Engram;
Megatron-FSDP with the FP8 expert gather, MuOwn, expert DP 2) on DCLM: 600 steps WSD stable (gbs 16 x 2048, lr 2e-3),
then two arms over the 300-step linear decay: bf16, and QAT (`--qat-format q4_k`, experts + shared experts, from
step 600). Validation: 32 x 16 x 2048 = 1.05 M held-out tokens, identical for every evaluation, each arm evaluated
with bf16 weights and with the experts fake-quantized (PTQ = the same code path, `--qat-start-iter 0`, no step):

| arm | bf16 | Q4_K | Q4_K_M (Q6_K tensors as Q6_K) | sym-g128 | Q4_K gap to its own bf16 |
|---|---|---|---|---|---|
| bf16 decay | 4.43960 | 4.44114 (+0.00154) | 4.44072 (+0.00111) | 4.44389 (+0.00429) | 0.00154 |
| QAT decay (Q4_K) | 4.44089 | 4.44162 (+0.00073) | 4.44144 (+0.00055) | 4.44502 (+0.00412) | 0.00073 |

- QAT halves the model's own Q4_K gap (0.00154 -> 0.00073, −53 %), as on s3 (−40 %), and the QAT model is robust to the
  exact format (Q4_K_M with Q6_K tensors: +0.00055). It does not carry over to another 4-bit format: sym-g128 stays
  +0.0041 (vs +0.0043): QAT has to train the format that ships.
- **But the deployed loss does not improve:** the QAT arm's bf16 loss is 0.0013 worse (its training loss runs
  ~0.001-0.002 above the bf16 arm from the first QAT steps on, e.g. 4.4337 vs 4.4320 at step 900), so at Q4_K it is
  4.44162 vs PTQ 4.44114 (+0.0005, within run-to-run noise of ~0.001). On s3 (500 steps, 2026-11-09) QAT was 0.0009
  better at INT4 than PTQ. Net: QAT on the experts is worth between −0.0005 and +0.001 nats at Q4 -- small either way.
- Step time: unchanged at this size (QAT arm 1.57-1.81 s/step vs 1.55-1.80 s/step, the fake quantization is
  ~0.1 ms per bucket here). First use compiles the CUDA kernel (~100 s once).
- One run per arm (no seeds repeated). Results: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/int4qat/tiny/`.

## 4. Tests

- `tests/unit/quant/test_int4_fake_quant.py` (10 tests, local, 2026-12-11: 10 passed; the two CUDA tests on the
  local 3090 Ti): every llama.cpp format against `libggml-base.so` of `submodules/llama.cpp/build-cpu` via ctypes
  (incl. an all-zero super-block, a constant sub-block, an all-positive row, outliers); error ordering
  Q8_0 < Q6_K < Q5_0 < Q4_K < Q4_0 and Q4_K < asym32 < sym128; RTN idempotence; Triton (and via the bench the CUDA
  kernel: 0.85 % elements differ from the torch reference on near-ties, MSE ratio 0.99999) vs torch, incl. offsets
  into a flat buffer with untouched gaps; Q4_K_M recipe and target-name selection.
- QAT smoke on two login H100s (`qat_tiny.sh ... smoke`, Megatron-FSDP, MuOwn, EP 1 / expert DP 2, 20 steps, QAT
  from step 10, experts + shared experts): with and without the FP8 expert gather, exit 0; `QAT_CHECK`: Q4_K in the
  bucket changed 97.7 % of the values, relative error 7.1 %, ≠ torch reference on 0.9 % (near-ties); loss continues
  smoothly through the switch (8.47 -> 7.99 -> 7.90); step time unchanged at this size (1.71-1.81 s before and after).
- HF export / llama.cpp path: unchanged by construction (QAT changes no parameter, name or shape; the main weights
  stay bf16 / fp32). Not separately re-run.

## 5. Recommendation

1. **Release recipe (no training, do it regardless):** experts Q4_K_M, all other matrices Q8_0, Engram tables Q4_0,
   measured +0.0033 vs +0.0073 for default Q4_K_M. Implemented as `scripts/llamacpp/quantize_ship.sh`
   (also the `ship` variant of `quant_eval.sh` and the default of `run_84b.sh`):
   `llama-quantize --tensor-type 'engram_table\.=q4_0' --tensor-type '^(?!.*_exps\.).*=q8_0'
   --token-embedding-type q8_0 --output-tensor-type q8_0 in.gguf out.gguf Q4_K_M` (first matching regex wins; the
   routed experts match none and keep the stock Q4_K_M rules, byte-identical to a stock Q4_K_M file). 84B size
   ~97 GB (experts 49.5 GB at 4.86 bpw, dense 2.6 GB, Engram 44.9 GB), ~9 GB less than stock Q4_K_M with its
   Q5_0 Engram fallback (`llama_cpp.md` §5). Checked tensor by tensor on the tiny model (`llama_cpp.md` §3).
2. **QAT in the single anneal phase: optional, off by default.** The remaining expert gap is +0.003; QAT halves a
   model's own gap but costs a similar amount of bf16 loss (§3: tiny −0.0005, s3 +0.0009 at Q4 vs PTQ). If tried:
   routed + shared experts, `--qat-format q4_k_m` (Q6_K tensors skipped), over the last ~10 % of the anneal (low lr),
   as a paired fork of the anneal (same data), decided on the Q4 loss of the export measured with `login_q4_eval.sh`
   (resolution ±0.0005-0.001 with 61k tokens; use more rows for this decision). Cost: ≤ ~0.65 s per 64k step on the 84B
   layout (§3), i.e. ≤ ~3-4 %, partly overlapped.
3. **Not during RL:** the vLLM rollouts run fp8/bf16 weights while a QAT trainer would compute log-probs with
   Q4_K weights; the policy mismatch would be of the order of KL(bf16 ‖ experts Q4_K_M) = 0.0038 nats/token (§2),
   comparable to typical importance-ratio clipping budgets and on top of the existing fp8-rollout / bf16-trainer
   mismatch. If QAT is wanted during RL, push fake-quantized expert weights to vLLM (apply `fake_quant_` to the
   gathered experts in `megatron/rl/vllm/weight_sync.py` before the push; same bf16 shapes, no vLLM change) so rollout
   and trainer agree; then the importance ratio is unaffected. Cheaper: QAT only in the anneal, RL on the bf16 policy,
   and a short (few hundred steps) QAT "touch-up" at constant tiny lr after RL if the post-RL Q4 gap is larger than
   the base one.
4. **Drafter / MTP head:** keep it out of QAT; it is small, ship it at Q8_0 (its acceptance rate is what matters, and
   Q8_0 is lossless here). If it is trained on the main model's hidden states, train it on the QAT'd model's states.
5. Open: the post-anneal checkpoint's gap (re-run `login_q4_eval.sh` on the anneal export; chat-format data), an
   imatrix GGUF for comparison, benchmark accuracy at Q4 via the llama.cpp path (needs a 512 GB node), the overhead
   measurement on the real 84B layout.

## 6. Update 2026-12-16: FP4 formats

`--qat-format` also takes `nvfp4 | nvfp4m | mxfp4 | mxfp4u | mxfp4m`, bit-exact with the vLLM fork's FP4 expert
serving (`OELLM_MOE_FP4`); details, the 84B accuracy table and serving measurements in
[`fp4_serving.md`](fp4_serving.md). Same eval as §2: experts NVFP4 (least-squares scales) +0.0036 ± 0.0007, NVFP4
(amax) +0.0040, MXFP4 +0.0050 .. +0.0069, next to Q4_K_M +0.0028 and sym-g128 +0.0074. The §5 recommendation changes
in one case: if RL rollouts are served in FP4, run the trainer with the same `--qat-format` (then trainer and rollout
policy are identical; the §5.3 mismatch disappears).
