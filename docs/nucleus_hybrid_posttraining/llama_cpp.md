# llama.cpp support for the ambitious hybrid

Written 2026-12-10. The fork [OpenEuroLLM/llama.cpp](https://github.com/OpenEuroLLM/llama.cpp) has a branch
`oellm/ambitious` with the architecture `oellm-ambitious`. It is the submodule `submodules/llama.cpp`.

What it gives users: Q4 GGUF files for llama.cpp, and later for Ollama and LM Studio once the code is upstream.
The reference implementation is the export's own `modeling_oellm_ambitious.py` (`oellm_autoexp/hf_export/oellm_ambitious/`).

**Status.**
- Every layer kind of the 84B main run is implemented: converter, graph, quantizer rules.
- On tiny random models, logits match HF (fp32, CPU) to 1e-4 in f32 on the CPU backend.
- Prefill, chunked prefill and token-by-token decode all match. Greedy decoding matches 50/50.
- The 84B itself has **not** been converted yet. Commands and sizes are in §5.

## 1. Layer kind → llama.cpp

| block (HF) | llama.cpp | notes |
|---|---|---|
| mHC residual (4 streams, Sinkhorn, pre / post / res) | the DeepSeek V4 fused ops `ggml_dsv4_hc_pre / _comb / _post` (CPU, CUDA, Metal, Vulkan, SYCL) | `hc_comb` with `eps = 0` runs the same normalizations as our log-space Sinkhorn. The converter stores the residual logits as `dst + n*src`. The coefficients use our rule `phi·x / max(rms(x), eps)`. An unfused fallback exists and matches HF too. |
| attention (NoPE, qk-norm, GQA, XSA, sigmoid output gate) | `build_attn` without `wo`, then XSA and the gate in the graph | `-ctk f32` gives 1e-4. With an f16 KV cache: max \|Δlogit\| 0.056 at logit scale 43, top-1 unchanged. |
| V layers (`kvshare`) | `build_attn_mha` over the KV cache of the source attention layer (no KV of their own) | XSA uses the source layer's value of the token from the same graph. A rotated (quantized) KV cache is supported. The residual gate ρ (negative in the 84B) is applied as `(1-ρ)·streams + ρ·hc_post(out/ρ)`. |
| CKDA (signed gate, β up to 2, l2-normalized q/k, low-rank output gate) | `ggml_gated_delta_net_ext` (the KDA per-channel gate) | The sign of α runs as a running sign on q/k inside the ubatch, the gauge used by FLA's kernel. The op runs on log\|α\|. The final state is un-gauged with the last token's sign, so the cached state is the true one. Conv without SiLU, as in `drop_silu`. |
| MoE (sigmoid router + expert bias, top-5, clamp 10, pab, shared expert) | `build_moe_ffn`: sigmoid gating, `exp_probs_b`, `swiglu_clamp`, weights / (Σ + 1e-20); new `hparams.pab_exp` hook for the post-activation norm | The shared expert and dense MLP are built in the model graph with clamp + pab. fp8 E4M3 expert tiles are dequantized at conversion exactly as HF does (fp32 product, rounded to bf16). |
| Engram (orders 2-4 × 8 heads, token map, sign hash, 4 per-stream gates, dilated conv) | rows hashed **on the host**, in a custom graph input, from the token ids. Predecessors come from the KV cells (`get_prev_tokens`, as in qwen4exp / DeepSeek V4.1). Then one `get_rows` per lookup table. | The hash is bit-exact: int64 wrap-around multiply, xor, floor mod. The token map is per layer. The conv is `conv_2d_dw_direct` with dilation 4 (im2col fallback). Its history lives in the layer's recurrent row. **One GGUF tensor per lookup table** (24 per layer) keeps convert / quantize memory near 10 GB, not 160 GB. |
| page-sparse attention (`page_maxpool`, per KV group, page 64, window 512, top 32) | **dense** | Exact while every page is selected: positions < (1 sink + 8 window + 32 top) × 64 = **2,624 tokens**. Beyond that, llama.cpp attends to more keys than the model was trained with. See §6. |
| tokenizer (SPM BPE, 262,144, byte fallback) | `llama` SPM vocab, no space prefix | Matches HF ids on 7 test strings: unicode, code, chat tags, CR/LF. |

Code:
- fork `src/models/oellm-ambitious.cpp`: the graph and the Engram hash;
- `conversion/oellm_ambitious.py`;
- small hooks in `llama-arch`, `llama-hparams` (`n_embd_r` covers the Engram conv history), `llama-graph` (pab, clamp), `llama-model` (memory filters: KV only for attention layers, recurrent rows for CKDA and Engram) and `llama-quant`.

The converter refuses options it does not implement: LDM residual, quantile routing, RoPE, kronlstm / ckda_attn blocks, fp8 Engram tables, and others.

## 2. Parity on tiny random models

`scripts/llamacpp/make_tiny_hf.py` builds the tiny exports:
- the layer pattern of `tiny_ambitious_args.sh`, `*ENLELVE*ELNELVE`;
- the 84B's options: token map, sign hash, learned per-stream gates, pab, expert bias, negative V-layer ρ, the sparse config;
- the full 262k vocab.

The tool is `scripts/llamacpp/parity.py` with the `llama_logits` helper. Method:
- The HF fp32 logits of prompt + 50 greedy tokens are compared with llama.cpp's logits of the same sequence.
- llama.cpp gets the sequence in chunks of 512, 7 and 1 tokens: one-shot, chunked, and decode with the state carried across ubatches.
- Separately, llama.cpp's own greedy continuation is compared with HF's.

Prompts: 4 texts (English, code, German, chat + `<think>`) and one 700-token random prompt.

| model | backend | max \|Δlogit\| (logit scale ~43) | max \|Δlogprob\| | top-1 | greedy |
|---|---|---|---|---|---|
| `tiny_bf16` (Engram dim 16, experts 128) | CPU f32 | 6.9e-5 – 1.4e-4 | ≤ 1.3e-4 | 100 % | 50/50 ×5 |
| `tiny_aligned_fp8` (fp8 experts, Engram dim 64, experts 256) | CPU f32 | 4.6e-5 – 6.8e-5 | ≤ 7e-5 | 100 % | 50/50 ×5 |
| same, unfused mHC fallback | CPU f32 | 7.0e-5 – 8.7e-5 | 1.0e-4 | 100 % | – |
| same, flash attention | CPU, f16 KV | 0.056 (the f16 KV, same without FA) | 0.061 | 100 % | 20/20 |

The test is sensitive. Each deliberate bug moves the logits far above the 1e-4 floor:

| deliberate bug | max \|Δlogit\| | top-1 |
|---|---|---|
| CKDA gauge dropped | 25 – 35 | 24 – 31 % |
| Engram conv dropped | 18 – 32 | 31 – 33 % |
| Engram off | 47 – 63 | 0 % |
| XSA off | 47 | 6 – 33 % |
| V-layer ρ ignored | 0.013 – 0.035 | – |
| 1 Sinkhorn iteration instead of 20 | 2.5e-3 – 4.2e-3 | – |

The tiny model's α_res is 0.01, so its mixing is near uniform. That makes the last two bugs small, but still 25–350× the floor.

**CUDA.**
- The fork builds with CUDA 13.1 for sm_86 (`build-cuda`).
- All ops of the graph run on the GPU: 2 graph splits, input only.
- The CUDA parity run is still open. The local RTX 3090 Ti was shared with another agent's training: OOM, then a CUDA "invalid argument" not yet traced. An earlier "CUDA parity" result was invalid: the GPUs were hidden from the subprocess. `parity.py` now takes `LLAMA_CUDA_VISIBLE_DEVICES`.
- Found and fixed: CUDA's `ssm_conv` supports kernel sizes {2,3,4,5,7,9,15} only. The Engram conv is now a dilated depthwise conv.
- Not tried: Metal, Vulkan.

## 3. Quantization (tiny, a stress test only)

`scripts/llamacpp/quant_eval.sh` runs `llama-perplexity --kl-divergence` against the f32 GGUF on 16 × 512 tokens of English docs. The model is `tiny_aligned_fp8`.

| variant | KLD | same top-1 |
|---|---|---|
| Q8_0 | 0.25 | 82.8 % |
| Q6_K | 0.65 | 67.3 % |
| Q4_K_M (Engram tables fall back to Q5_0) | 2.62 | 32.1 % |
| Q4_K_M + Engram Q8_0 | 2.56 | 32.4 % |
| Q4_K_M + Engram F16 | 2.56 | 32.8 % |
| Q4_K_M + Engram Q4_0 | 2.82 | 30.1 % |
| Q4_0 | 3.84 | 23.7 % |
| **release recipe** (`quantize_ship.sh`: experts Q4_K_M, other matrices Q8_0, Engram Q4_0; 2026-12-13) | 1.16 | 52.2 % |
| KV f16 | ≈0 | 100 % |
| KV q8_0 (flash attention) | 0.11 | 93.3 % |

How to read these numbers:
- A random-init model with peaked logits (lm_head std 0.5) is far more sensitive to quantization than a trained model. Its perplexities are meaningless.
- Only the ranking carries over. Engram tables at Q8_0 cost about nothing over F16. At Q4_0 they add about 10 % to Q4_K_M's KLD.
- The 84B's real gaps are the next measurement (§5).
- Engram rows are 64 wide, so they cannot take K-quants (256 blocks). The choices are Q8_0, Q5_0 (Q4_K_M's own fallback) and Q4_0.
- The quantizer keeps the mHC projection, the Engram norms / conv and the ±1 sign rows unquantized. Q4_0 cannot represent -1.

**Release recipe** (`scripts/llamacpp/quantize_ship.sh`; why: `int4_qat.md` §2/§5, measured on the 84B +0.0033 nats
vs +0.0073 for stock Q4_K_M). The exact invocation (the fork's `llama-quantize` takes regexes, `std::regex_search` on
the tensor name, first matching `--tensor-type` wins, in CLI order; a matched tensor skips the Q4_K_M rules):

```bash
llama-quantize \
  --tensor-type 'engram_table\.=q4_0' \
  --tensor-type '^(?!.*_exps\.).*=q8_0' \
  --token-embedding-type q8_0 --output-tensor-type q8_0 \
  amb-bf16.gguf amb-ship.gguf Q4_K_M
```

- Routed experts (`blk.N.ffn_{gate,up,down}_exps`) match no pattern and keep Q4_K_M's own rules: Q4_K, and Q6_K for
  `ffn_down_exps` of the `use_more_bits` layers (25 of the 48 MoE layers in the 84B; the layer index is parsed from
  the name, so overriding the shared-expert `ffn_down` does not shift it).
- Engram lookup tables (`blk.N.engram_table.<l>`, 24 per layer): Q4_0.
- Everything else that the quantizer quantizes at all goes to Q8_0: attention / V layers (`attn_q/k/v/output/gate`),
  CKDA (`attn_*`, `ssm_beta`, `ssm_f_a/f_b`, `ssm_g_a/g_b`), shared experts (`ffn_*_shexp`), a dense MLP if present,
  the Engram key / value projections, `token_embd`, `output`, and an MTP / nextn head if the converter ever emits one
  (it does not today; the catch-all covers it). Norms, router, expert bias, mHC, Engram norms / conv / sign / gates,
  CKDA conv1d and 1-D tensors stay as converted.

Verified 2026-12-13 on `tiny_aligned_fp8` (CPU build of the fork at 998300d66; `/home/korbip/Work/llamacpp_ambitious_work/ship/check_types.py`
reads both GGUFs with the fork's `gguf-py` and checks every tensor against the rule above): 229 tensors, all as
intended (attention / CKDA / shared / Engram projections / embedding / head BF16->Q8_0, 12 Engram tables Q4_0,
expert gate / up Q4_K, `ffn_down_exps` Q6_K in MoE layers 1, 4, 7, 15 and Q4_K in 9, 12, as `use_more_bits` predicts for 16 layers); the 18 expert
tensors are byte-identical to the stock Q4_K_M file. The file loads and runs (`llama-perplexity --kl-divergence`, row
above; `llama-completion`). On the tiny model the size is meaningless (the 262k-vocab embedding and head dominate).

## 4. Running it

```bash
scripts/llamacpp/build.sh cpu            # or cuda; -> submodules/llama.cpp/build-<kind>/bin (+ llama_logits)
python submodules/llama.cpp/convert_hf_to_gguf.py <hf export> --outtype bf16 --outfile amb.gguf
scripts/llamacpp/quantize_ship.sh amb.gguf amb-ship.gguf          # the release Q4 recipe (§3)
llama-cli -m amb-ship.gguf -c 2048 -ngl 99 --n-cpu-moe 30 -ot "engram_table=CPU" --jinja
```

Notes:
- **`-ot engram_table=CPU`**: with `-ngl`, the Engram tables would otherwise follow their layer to the GPU (80 GB per layer at bf16). They are gathered row-wise, so CPU (mmap) is right.
- The GGUF context length is capped at 1M (the HF config says 1e8). Pass `-c`.
- Not supported: speculative decoding / recurrent rollback (`n_rs_seq > 0` asserts), and tokens shared by several sequences in one ubatch (Engram history). Plain parallel sequences are untested.

## 5. The 84B: next step (prepared, not run)

Export: MN5 `/gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_105000` (232 GB). Its shape:
- 104 layers: 48 MoE, 42 CKDA, 6 attention, 6 V, 2 Engram (layers 2 and 52);
- h = 2048; attention 16 × 256 with 2 KV heads; CKDA 16 × 128;
- 360 experts × 768, top-5;
- Engram: 24 lookup tables × 26.0M rows × 64.

Script: `scripts/llamacpp/run_84b.sh {build,convert,quantize,kld,hf_greedy}`. Run it on a node with ≥ 400 GB RAM: an MN5 ACC node (512 GB + 4 H100) or a JUPITER node.

**Blocker: disk.** ehpc533 scratch is over quota (implementation.md). `OUT` needs about 750 GB (BF16 + Q8_0 + release recipe + stock Q4_K_M).

The steps:
- `kld` runs at ctx 2048, below the sparse threshold, so llama.cpp's dense attention is exact there.
- `hf_greedy` runs HF bf16 on the GPUs against the Q8_0 / Q4 GGUFs on the CPU.

Parameter count from the config:

| part | params |
|---|---|
| routed experts | 81.5 B (1.70 B per MoE layer) |
| Engram tables | 79.8 B (39.9 B per layer) |
| embeddings + head | 1.07 B |
| CKDA | 0.75 B |
| shared experts | 0.23 B |
| attention + V layers | 0.31 B |
| mHC | 0.02 B |
| active per token (+ 48 Engram rows) | ≈ 3.0 B |

GGUF sizes (estimates):

| file | routed experts | dense (2.45 B) | Engram | total |
|---|---|---|---|---|
| BF16 | 163 GB | 4.9 GB | 160 GB | **327 GB** |
| Q8_0 | 86.6 GB | 2.6 GB | 84.8 GB | **174 GB** |
| Q4_K_M + Engram Q8_0 | ~49 GB | ~1.6 GB | 84.8 GB | **~136 GB** |
| Q4_K_M (Engram Q5_0) | ~49 GB | ~1.6 GB | 54.9 GB | **~106 GB** |
| Q4_K_M + Engram Q4_0 | ~49 GB | ~1.6 GB | 44.9 GB | **~96 GB** |
| Q4_0 | 45.9 GB | 1.4 GB | 44.9 GB | **~92 GB** |
| **release recipe** (experts Q4_K_M, dense Q8_0, Engram Q4_0) | 49.5 GB | 2.6 GB | 44.9 GB | **~97 GB (90 GiB)** |

The expert column of the Q4_K_M rows: 81.5 B params, gate / up at Q4_K (4.5 bpw), `ffn_down_exps` at Q6_K
(6.56 bpw) in 25 of the 48 MoE layers, Q4_K in 23: 4.86 bpw, 49.5 GB. The release recipe is ~1 GB over stock Q4_K_M
with Engram Q4_0 and ~9 GB under stock Q4_K_M (whose Engram tables fall back to Q5_0).

**Where it runs (release recipe; estimates, nothing measured).**

*A 24 GB GPU.*
- On the GPU: the dense part (~2.6 GB at Q8_0 in the release recipe), KV cache (12 KB per token: 6 layers × 2 × 2 heads × 256 × f16), CKDA states (44 MB per sequence) and compute buffers. That is about 5–6 GB, leaving about 17 GB for ~16 MoE layers' experts (1.03 GB each).
- In RAM: the other ~32 layers' experts, about 33 GB.
- Engram tables: mmap. Page cache if there is RAM, otherwise SSD.
- So a 64 GB-RAM desktop with a 24 GB GPU runs it.

*A Mac with 128 GB unified memory* holds everything with the release recipe (~97 GB).

*Comparison:* Qwen3.5-35B-A3B at Q4 is ~20 GB and fits a 24 GB GPU whole. **Our expert pool alone is ~49.5 GB at Q4.** On 24 GB GPUs we depend on expert offload. This is a real disadvantage for the "beat Qwen3.5-35B-A3B on consumer hardware" goal.

**Speed (24 GB GPU + DDR5).** Per decoded token:
- about 0.69 GB of active expert weights (5 × 48 × 4.7M at 4.84 bpw);
- about 0.43 GB of that read from RAM for 31 CPU layers, about 7 ms at ~60 GB/s;
- GPU part plus 104 layers of mHC / launches: an estimated 3–5 ms.

That gives about 60–80 tok/s at best; ~25–45 tok/s is a realistic guess. On an M-series Max / Ultra the estimate is 40–60 tok/s.

**Engram cost per token.** 2 layers × 24 lookups give 48 rows of 68 B (Q8_0). From RAM that is negligible, about 50 cache misses. From an uncached SSD it is 48 random 4 KB reads. The input prefetches them (`llama_prefetch_rows`, as qwen4exp / DSV4.1 do), so it is about 0.2–1 ms with NVMe queue depth. The host hash is O(48) integer operations per token.

Prefill:
- CKDA runs the recurrent delta net op, so prefill is linear in length but sequential per head.
- Dense attention over 6 layers is the long-context cost; there is no sparse speedup yet.

## 6. Open items and decisions

- **Real-model validation:**
  - run `run_84b.sh` (needs disk + a 512 GB node);
  - check the KV-share / Engram parity on the real weights;
  - measure the Q4 gaps: KLD and top-1 on our valid text, a few benchmark tasks via `llama-server`.
- **CUDA parity** on a free GPU: `LLAMA_CUDA_VISIBLE_DEVICES=0 LLAMA_NGL=99 CUDA_VISIBLE_DEVICES= parity.py ... --bin build-cuda/bin/llama_logits`.
- **Sparse attention beyond 2,624 tokens:**
  - v1 is dense, so long-context behaviour differs from training. Dense sees more keys; quality is unmeasured.
  - `page_maxpool` per KV group fits the existing `ggml_top_k_mask` / `build_top_k_mask` machinery (Kimi-K3.1 / qwen4exp sparse attention): per-group page scores from max-pooled keys, top-32 pages plus sink and window as an additive mask.
  - Decide whether the consumer build should match training (sparse) or run dense.
- **Engram tables and `-ngl`:** the tables must be pinned to the CPU by default instead of relying on `-ot`. This needs a placement hook in the loader.
- **Speculative decoding / MTP:** needs the rs_replay path. The CKDA gauge state must then be stored per pending token.
- **Upstreaming to ggml-org/llama.cpp:**
  - Their AGENTS.md requires the user to own and review the PR (commits say `Assisted-by`; no autonomous PRs).
  - A new architecture this large should be announced in an issue first.
  - The new code reuses existing ops only: gated delta net KDA, DSV4 HC ops, conv_2d_dw_direct, get_rows. No new kernels are needed, so review is mostly the model file and converter.
  - Ollama and LM Studio follow llama.cpp releases.
- **Licences:** llama.cpp is MIT. FLA (the CKDA reference) is MIT. The GGUF carries the model weights under the model's own licence; that decision is open.
