# Post-training implementation: what exists, how to run it, what is tested

Companion to the plan ([`README.md`](README.md)). Written 2026-12-10. Every stage of the plan has its code and
configs. CPU tests pass locally. GPU checks are packaged in one job for MN5's interactive GPU node; see §6 for
their status.

**Rules that apply to every stage.**
- New submissions only. Nothing here changes, requeues or cancels an existing Slurm job (AGENTS.md).
- Sync before enqueueing: `./sync_to_marenostrum.sh <name>`, then run from `$R/autoexp_<name>`.
- ehpc533 is over quota (103 %, since 12-08). `acc_ehpc` and `acc_xehpc` refuse new jobs; only
  `acc_interactive` (alogin3, 1 node, 2 h) is accepted.

---

## 1. Anneal (plan §3) and the data-optimality machinery (plan §4)

| piece | file |
|---|---|
| shared base: WSD 1-sqrt to 0 from the 111,899 branch point, own checkpoint dirs, 7 fixed valid sets + hook for new ones | `config/experiments/korbi/posttrain/anneal_base_mn5.yaml` |
| A0.2 / A0.3 decay probes (10B / 60B tokens, main run's own data stream) | `anneal_decay_probe_mn5.yaml` |
| D1 / D2 micro-anneals (64 nodes, gbs 256, 10B tokens; arms M0, G1-G6, D2_01-08, VERIFY; packing plans off) | `anneal_micro_mn5.yaml` |
| final anneal template (500B default, `aux.anneal_mix`, saves every 500) | `anneal_final_mn5.yaml` |
| A0.1 merge probe (95k/100k/105k/110k exports, uniform / linear) + fast panel | `merge_probe_a01_mn5.yaml`, `scripts/korbi/posttrain/merge_probe_a01_mn5.sh`, `config/evals/posttrain_fast_panel_mn5.yaml` |
| branch protection (hard links, read-only) and per-arm seeding | `scripts/posttrain/anneal/protect_branch_ckpt.sh` |
| fresh-document views (replays the run's sampler, drops consumed documents) | `scripts/posttrain/anneal/fresh_doc_views.py` |
| anneal mixes from group specs (G1-G7 over every v8ml source) | `scripts/posttrain/anneal/build_anneal_mix.py`, `config/posttrain/anneal_groups_v1.yaml` |
| annealing scaling law fit (Tissue et al.): anneal length | `scripts/posttrain/anneal/anneal_law_fit.py` |
| data-mixing-law fit + constrained optimum: anneal mix | `scripts/posttrain/anneal/mix_law_fit.py` |
| merging of ambitious exports (fp8 experts, fp32 tensors, Engram tables) | `scripts/model_merging/merge_hf.py` |

Order (commands in each config's header):
1. `protect_branch_ckpt.sh protect`.
2. `fresh_doc_views.py --preset main_111899`, on a CPU node.
3. `build_anneal_mix.py --all-arms`.
4. The decay probes, the micro-anneals, then the fits.
5. The final anneal.

The 110k HF export does not exist yet; the merge probe's step 1 makes it.

## 2. SFT (plan §5) -- no separate phase since 2026-12-11

The user decided on one training phase: the chat data goes into the anneal as masked documents
([`single_phase_anneal.md`](single_phase_anneal.md)). The pieces below are reused by that path (the renderer, the
converter's normalization). The SFT configs are deprecated.

| piece | file |
|---|---|
| ChatML assistant-only loss (`--sft-tokenizer-prompt-format chatml`), the pretraining sets' rendering | Megatron `megatron/core/tokenizers/text/libraries/sft_tokenizer.py` |
| several conversations per jsonl line, one `cu_seqlens` segment each | Megatron `megatron/training/datasets/sft_dataset.py` |
| HF chat template, token-identical to the Megatron rendering (think / no-think, tools) | `oellm_autoexp/hf_export/chat_template_oellm.jinja`; written into every export by `export_ambitious.finish_export` |
| dataset converter (messages, ShareGPT, reasoning fields, tool calls) with decontamination export / drop | `scripts/posttrain/sft/build_sft_jsonl.py` |
| 84B SFT config (`--pretrained-checkpoint` finetune semantics, caps pinned, ablation knobs) | `config/experiments/korbi/posttrain/sft_ambitious_mn5.yaml` |
| tiny smoke of the same code path | `scripts/posttrain/sft/sft_smoke.sh`, `sft_ambitious_smoke_mn5.yaml` |

Rendering facts, matching the pretraining renderer `scripts/datamix_v8/tokenize_gt.py`:
- tool results are `tool` turns;
- `<tool_call>` / `</tool_call>` are single tokens (ids 11 / 12);
- every conversation starts with `<bos>`;
- padding is `<unk>` (id 0).

## 3. RL with vLLM rollouts and Megatron-RL (plan §6)

```
trainer (Megatron, train_rl.py)                       vLLM servers (one per node, DP4 x EP)
  per iteration:                                         oellm_ambitious + VLLM_SERVER_DEV_MODE RL routes
  1. gather fsdp_dtensor layout, layer by layer   ---->  /pause  /start_weight_update
     convert (exporter's own code)                       /update_weights  <-- NCCL broadcast (packed)
     push: NCCL (rank 0 + every worker)                  refit in place (CUDA graphs keep their addresses)
           or safetensors (shared FS)                    /finish_weight_update  /resume
  2. rollouts: render chat template, token ids  ---->   /v1/completions (token ids + logprobs)
  3. GRPO update (IS-corrected, fused logprobs)
```

| piece | file |
|---|---|
| remote inference interface (least-loaded routing, epoch stamps) | Megatron `megatron/rl/inference/vllm_remote.py` |
| weight push (gather / convert / NCCL or disk) | Megatron `megatron/rl/vllm/weight_sync.py` |
| ctypes NCCL sender (unique-id rendezvous; no vLLM import in the trainer) | Megatron `megatron/rl/vllm/nccl.py` |
| wiring (`--rl-inference-backend vllm`, `--rl-vllm-*`, `--rl-fused-logprobs`) | Megatron `megatron/rl/rl_utils.py`, `megatron/training/arguments.py` |
| converter: training tensors → served names (HF exporter's `convert_layer`, experts stacked on GPU, Engram tables skipped, V-layer rho as a tensor) | `oellm_autoexp/hf_export/inmemory.py` |
| in-place refit in the vLLM model (`begin_refit` / `refit_weights` / `finish_refit`) | vLLM `vllm/model_executor/models/oellm_ambitious.py` |
| vLLM transfer backends `oellm_nccl`, `oellm_disk` | vLLM `vllm/distributed/weight_transfer/oellm_engine.py` |
| per-node launcher (trainer nodes / server nodes, endpoints file per job step) | `scripts/posttrain/rl/rl_node.sh`, `scripts/posttrain/rl/vllm_server.sh` |
| 84B RL config (32 trainer + 16 vLLM nodes by default, DAPO clip, no KL, frozen Engram tables + router bias) | `config/experiments/korbi/posttrain/rl_ambitious_mn5.yaml` |
| environments, tools, sandbox, offline web, verifiers | `oellm_autoexp/rl/` (see [`rl_environments.md`](rl_environments.md)) |

**Design decisions:**
- **vLLM's stock reload does not fit our model.** The layerwise reload puts layers on the meta device and
  needs every parameter, but the Engram tables live in host memory. The model also keeps derived copies of
  weights that CUDA graphs captured by address.

  The model therefore refits in place and rebuilds those copies in place: the fp32 router and phi copies,
  the Engram gate products, the repeated conv filter and the fp8 expert scales. `finish_refit` refuses any
  rebound storage.
- **The trainer does not import vLLM.** vLLM's trainer engine pulls in most of vLLM (zmq, …), which the
  training image lacks. The sender is a small ctypes NCCL communicator that speaks vLLM's packed wire format
  and its unique-id + warm-up handshake. Tensors go widest dtype first, so every unpacked view is aligned.
- **What is frozen in RL:**
  - Engram tables: never sent, refused by the servers, `engram_lr_mult 0`.
  - Router biases: `moe_router_bias_update_rate 0`.
  - The V layers' rho can train: it travels as `model.layers.<i>.v_res_gate` into a vLLM buffer.
- **No full-vocabulary logits in the trainer** (`--rl-fused-logprobs`): the logprob is minus the Liger fused
  head's per-token cross entropy. This needs `output_z_loss_coeff` off, because the kernel puts the z-loss
  into its gradient.
- **Synchronous collection.** Weights are pushed once per training iteration, before the rollouts.
  `megatron_rl_inference_mode` does this when the backend is vLLM.

**Single-turn eod.**
- Megatron-RL asserts that a finished single-turn completion ends in the tokenizer's eod (`<eos>`, id 2).
  The chat model stops at `<|im_end|>` (id 20).
- `vllm_remote` therefore appends `<eos>` after a stop on `<|im_end|>`, without an inference logprob;
  Megatron fills it from the trainer's own logprob. Pretraining chat documents also end in
  `<|im_end|><eos>`.
- The environments' opt-in `merged` rollout mode (one row per episode) assumes an append-only history, so
  leave it off with this backend.

**Not implemented (known gaps):**
- routing replay: vLLM would need to return the experts it routed to;
- asynchronous / partial rollouts with mid-sample weight switches;
- per-token staleness masks.

The importance correction (`--rl-inference-logprobs-is-correction`) covers the vLLM-vs-Megatron numerics.
Whether routing replay is needed is decided by the logprob mismatch the GPU test measures.

### 3.1 Environments: tool use without internet ([`rl_environments.md`](rl_environments.md))

- **Agents.** `OellmMathAgent`, `OellmVerifiableAgent` (code / IF / QA / answer verifiers) and the multi-turn
  `OellmToolUseAgent`. All read local jsonl below `$OELLM_RL_DATA`; configs are in
  `config/posttrain/rl_envs/{math,tool_use,mix_v0}.yaml`.
- **Sandbox.** Every model-issued command runs in an isolated per-episode workspace, with no network and
  with CPU / memory / time / output limits. Backends, in order: bwrap, Apptainer (for SWE-style images), or
  rlimit + unshare + Landlock.
  - The sandbox refuses to start rather than run unconfined.
  - Hidden tests are copied in only after the episode.
  - The GPU job probes what the compute nodes allow (`SANDBOX_PROBE`).
- **Offline web.**
  - One SQLite store per corpus: a page cache keyed by normalized URL, plus a BM25 index.
  - One HTTP service per node: `web_search` / `web_fetch`, optionally a replay proxy that serves cached
    pages and a fixed "not cached" page for everything else.
  - Filled by a recorder that runs where there is internet (the workstation: SearXNG / Brave / static
    search, or record-through).
  - An SSH tunnel through the login node is documented as an option for recording and evaluation only.
    It is not for RL: results are non-deterministic, rate-limited, can be reward-hacked against the live
    web, and the login nodes kill processes after 300 s CPU.
- **Mock APIs.** Function-calling environments with mocked tools (DeepSeek-V4.1 style); the reward comes
  from the call log plus the final answer.
- **Synthetic file-system tasks.** `oellm_autoexp/rl/synth_fs.py` generates 10 families; an untouched
  workspace scores 0 and the reference solution scores 1.

## 4. Evaluation

- The fast panel (`config/evals/posttrain_fast_panel_mn5.yaml`) is used for sweeps.
- The full FLAG suite runs through the typed launcher (`scripts/evals/launch.py`).
- Chat / reasoning evals with an offline judge are **not configured yet** (plan §7.2): the judge model and the
  reference models still have to be downloaded via JUPITER + hpctransfer.

## 5. Remaining work: data and decisions only

**Data to gather:**
- anneal candidate sources for G2e (English worked solutions), G4-IF (instruction following), G5 (reading
  comprehension + abstention, incl. synthetic span-QA from our corpus) and G7 synthetic long-context tasks;
  tokenized, decontaminated, added to `anneal_groups_v1.yaml`;
- the new fixed validation sets of plan P0.5;
- SFT blocks B1-B8 (plan §5.2), through `build_sft_jsonl.py` with the decontamination pass;
- RL task files under `$OELLM_RL_DATA`:
  - math / code / IF / reading-comprehension prompt sets, decontaminated and filtered by the R0 pass
    rate;
  - 20-50k synthetic file-system tasks;
  - SWE tasks with SIF images built on the workstation (start with 200-500);
  - a Wikipedia store plus multi-hop QA sets mapped to it;
  - recorded pages for browse-QA;
  - mock-API tasks (APIGen-MT / ToolACE / Hermes conversions);
  - multilingual prompts (`rl_environments.md` §data);
- offline wheels for `math-verify`, `latex2sympy2_extended`, `antlr4-python3-runtime`;
- the judge and reference models for the chat evals.

**Decisions** (plan §11):
- anneal now vs later, and its budget;
- the target-vector weights;
- the multilingual share and language list;
- one hybrid model vs Instruct + Thinking;
- the teacher / licence policy;
- the RL route (implemented: B);
- QAT;
- the BSC hours request.

## 6. Tests

| suite | where | status |
|---|---|---|
| anneal tooling (fresh views vs Megatron's own sampler, mix builder, both fits, merge_hf) | `tests/unit/test_{fresh_doc_views,build_anneal_mix,anneal_law_fit,mix_law_fit,merge_hf}.py` | 46 passed (CPU) |
| SFT (ChatML masks with the real tokenizer, packing segments, template == Megatron token ids, converter) | `tests/unit/test_{chat_template_oellm,build_sft_jsonl}.py`, Megatron `tests/unit_tests/{tokenizers/test_sft_chatml,data/test_sft_dataset_chatml}.py` | 43 + 11 passed (CPU) |
| RL trainer side (endpoints, packing = vLLM consumer rule, expert ordering, remote interface vs a mocked server, disk push vs a stub server) | `tests/unit/rl_vllm/test_vllm_rollouts.py` | 9 passed (CPU) |
| environments (sandbox isolation on rlimit + bwrap, tools, offline web + replay proxy, episode runner masks / logprobs, rewards, agents through Megatron-RL's rollout pipeline) | `tests/unit/rl/` | 103 passed, 1 skipped (live Apptainer needs a SIF) |
| Megatron mirror files | `tests/unit/test_megatron_mirror.py` | passed (regenerated) |
| **GPU**: vLLM refit (bf16 / fp8 experts, DP1 with CUDA graphs and DP2 + EP, NCCL and disk) vs HF; tiny Megatron model → export → served → `train_rl.py` with disk push (= export, bit-exact) and 3 GRPO iterations with NCCL pushes and fused logprobs; SFT smoke | `scripts/posttrain/gpu_tests/run_gpu_tests.sh` via `config/experiments/korbi/posttrain/posttrain_gpu_tests_mn5.yaml` | see below |

**GPU results (2026-12-10, `GPU_TESTS PASS`).** Run on the MN5 login node's own 4 H100s (`alogin2`, no Slurm
job): `bash scripts/posttrain/gpu_tests/login_node.sh <workdir> refit,rl,sft` from a synced snapshot. The
`acc_interactive` job (`posttrain_gpu_tests_mn5`) runs the same driver.

| check | result |
|---|---|
| sandbox probe on the MN5 node (inside the image) | no bwrap / Apptainer / user namespaces; Landlock ABI 6 → `rlimit` backend with file-system + network isolation, **no PID isolation** |
| vLLM refit, bf16 and fp8 experts × {NCCL DP1 + CUDA graphs, NCCL DP2 + EP, disk} | 6 / 6: refitted server == fresh server on the same weights (max \|Δlogprob\| 0.0000, identical greedy) |
| tiny Megatron model (every layer kind) → export | pass |
| `train_rl.py`, disk push, reference-KL path | pass; pushed tensors == HF export bit-exact (295 + 2 V-layer rho) |
| `train_rl.py`, NCCL push, 3 GRPO iterations, fused logprobs, no reference model | pass; push 0.3-0.8 s; `pi_over_pi_old` 0.99998 |
| SFT smoke (ChatML, packed, 2 GPUs) | pass |

**Bugs the GPU tests found and fixed.**
- vLLM port:
  - V-layer gate with a split mHC read (3-tuple pending);
  - refit of inference tensors: the derived copies and the fp8 scales are updated under inference mode.
- Megatron:
  - the `fsdp_dtensor` `--pretrained-checkpoint` fallback read `args.load = None`;
  - the `fsdp_dtensor` preprocessing resolved parameters one wrapper level too high under `train_rl`'s
    Float16Module, which would also break RL checkpoint saves;
  - `openai` is now optional;
  - no reference model when `grpo_kl_beta` is 0;
  - pad id 262144 lies outside the embedding: pad with `<unk>`, and treat id 0 as a valid pad;
  - the fused logprobs come back in the training dtype;
  - the vLLM generation budget is `seq_length - prompt`.
- Environment:
  - the weight push needs one NCCL version on every peer, so vLLM loads the image's libnccl 2.31.2
    (`VLLM_NCCL_SO_PATH`; its own wheel brings 2.29.7, and the handshake hangs);
  - the training image resets `PYTHONPATH`; pass it with `--env`;
  - `$HYB/pylibs_rl` holds openai / fastapi / uvicorn (`scripts/posttrain/rl/build_pylibs_rl.sh`);
  - MoonEP's NVLink buffer is not supported on the login nodes (tests there use alltoall);
  - vLLM 0.32's completions endpoint needs a tokenizer even for token-id prompts.

**Open item from the tests.** vLLM vs HF per-token parity on random tiny models fails on long prompts, even
for the standard variants without V layers. The mean NLL agrees and greedy decoding matches. It looks like MoE
routing flips at near-tied router logits, but that is unconfirmed. The refit is therefore judged against a
fresh vLLM server, not against HF. Re-check the vLLM port's parity on a real export: the latest one was
validated before the V layers.

RL sandbox hardening (seccomp, Landlock signal scope) and the sandbox service on the vLLM nodes: [sandbox.md](sandbox.md).

**Rollout inference speed** (batch-size limits, why no expert offload, speculative decoding with CKDA / Engram state rollback, the MTP drafter path, the 84B benchmark to run): [`inference_speed.md`](inference_speed.md).

**Judges and reward models** (where a judge is needed, candidates, biases, validation, rubric rewards in RL, phases J0-J5, decisions): [`judges.md`](judges.md).

**RL algorithm options** (DAPO dynamic sampling, Never Give Up with async-lite carry-over, NGU-anchored / Dr. GRPO advantages, DAPO overlong / Kimi / L1 length rewards, loss aggregation; the 84B defaults; two bugs fixed: the filter flag crashed, every collection reused the same prompts): [`rl_algorithms.md`](rl_algorithms.md).

**Distillation traces from self-hosted teachers** (teacher survey + licences + downloads, prompt pool, decontamination, pass@k difficulty, diversity, adaptive multi-teacher generation incl. agentic traces through our RL envs, verification, student-NLL selection, ChatML conversion, post-translation, compute estimate): [`teacher_traces.md`](teacher_traces.md).

**Network emulation for tool use** (HTTPS replay proxy with an offline CA, sandbox proxy / CA env, cache built from training-data URLs + Wikipedia dumps, staging to the rollout nodes): [`network_emulation.md`](network_emulation.md).

Chat / reasoning eval harness (generative suite, JUPITER + MN5 runners, first numbers): [`chat_evals.md`](chat_evals.md).

**llama.cpp / GGUF** (fork submodule `submodules/llama.cpp`, architecture `oellm-ambitious`, tiny-model parity, Q4 sizes and the prepared 84B conversion): [`llama_cpp.md`](llama_cpp.md).

**Power sampling** (Karan & Du "Reasoning with Sampling": block-wise MH towards p^alpha, HF / vLLM backends, Qwen2.5-Math-1.5B MATH500 reproduction, equal-budget comparison, hybrid prefix-cache finding, the 84B command, uses for eval / data / RL): [`power_sampling.md`](power_sampling.md).

**Prefix caching** (vLLM align-mode CKDA / Engram checkpoints: exactness audit, savings for GRPO vs multi-turn, RL server default, routing affinity, regression test): [`prefix_caching.md`](prefix_caching.md).

**DeepInfer on Hopper** (verdict: do not port; vLLM + DSpark for the DeepSeek teacher; slice benchmarks; DSpark refuses PP): [`deepinfer_hopper.md`](deepinfer_hopper.md).
- Latent reasoning prototypes (RiM / Coconut / CoT / ATF-lite at 1B, and how RiM enters the anneal + RL): [`latent_reasoning.md`](latent_reasoning.md).

**Single training phase: chat data inside the anneal** (masked chat documents: `.lossmask` sidecar + `--dataloader-loss-mask-sidecar`, per-group losses `--log-loss-groups`, `build_chat_mask_data.py` / `mask_chatml_shards.py`, the CH group and chat-share arms, two-phase chat ramp, launch readiness + enqueue commands): [`single_phase_anneal.md`](single_phase_anneal.md).

**Generated tool environments** (multi-hop web QA over the Simple English Wikipedia store, messy-data analysis, repo bug-fix with hidden tests; verifier registry, task sets on MN5, smoke runs): [`tool_environments.md`](tool_environments.md).

**Decode baseline and drafters** (the user's tuned vLLM decode settings as server defaults + login-node 84B measurement, the unseeded-T=1 question; MTP in the anneal + export + vLLM, a post-hoc DFlash pipeline, tiny end-to-end tests): [`decode_baseline.md`](decode_baseline.md), [`drafter.md`](drafter.md).

**Post-training datasets** (licence registry + decisions, streamed / deduped / decontaminated RL task sets and masked chat shards on MN5 with token counts, identity templates, the official IFEval / IFTrain / IFBench checkers and their coverage): [`datasets.md`](datasets.md).

**Q4 / INT4 and QAT** (measured Q4_K_M gap of the full-depth 84B per tensor group, the release recipe experts Q4_K_M + rest Q8_0, exact-llama.cpp Q4_K fake quantization in the Megatron-FSDP gathers, tiny QAT test, recommendation for anneal / RL): [`int4_qat.md`](int4_qat.md).

**RL validation** (s3 learning-signal probe / run, everything-on test, vLLM server / sandbox / push failures, RL checkpoint state and exact resume, full async RL, MTP head in the push): [`rl_validation.md`](rl_validation.md).
- Judge harness (judge client, pairwise / LC / rubric judging, `rubric_judge` reward, meta-eval tooling) and the grader validation against the Qwen3 report: `judge_harness.md`, `chat_evals.md` §5 and §7.
- OpenEuroLLM post-training-hub review (Prelude 9B SFT v3 evidence: LR window, EU bridge, multi-turn IF, replay, DPO failures, eval gates) mapped onto the single-phase anneal, with ranked action items: [`posttraining_hub_review.md`](posttraining_hub_review.md).
- Hub-review action items implemented for the anneal (`--loss-token-floor` token-weighted chat loss, `/think` `/no_think` mode flag + compliance gate, translation bridge rows + script whitelist, chat-shard hygiene check with the OpenThoughts3 truncation finding, epoch caps + late chat ramp in the mix builder): [`anneal_hub_actions.md`](anneal_hub_actions.md).
- Multi-turn tool-call traces from our teachers for the anneal chat mix (function calling with user / tool simulators and mock domains, RL-environment sessions with verified follow-ups, the pi coding-agent harness in our sandbox), stand-in runs, GPU-h estimate: [`tool_traces.md`](tool_traces.md).
- Anneal packing at 64k: chat-aware packing plans (whole conversations in every masked chat sample, text untouched, related-document groups `group_id` with attention across them; B2 loss tokens 86.0 % -> 100.0 %, B7 28.1 % -> 99.9 %), plan-building commands before the anneal: [`anneal_packing.md`](anneal_packing.md).
- Cooldown schedule tooling (micro arms K / Dm, trunk + tail config, merge weights, merging Megatron checkpoints directly, online weight averaging in Megatron, adaptability probe config, law fit on merge schedules), tested on the tiny model: [`cooldown_schedule.md`](cooldown_schedule.md) §6.
- Synthetic chat data against the pool's deficiencies (thinking levels `/think low|medium|high`, no-think, EU bridge, multi-turn IF, safety, identity, long-context QA, persona chat), seed-only regeneration of licence-blocked sets, problem synthesis for RL, tool traces vs the real DS-V4.1-Flash: [`synthetic_data.md`](synthetic_data.md)
- Masked chat shards v1 on MN5 (`anneal_sources/chat_sft_v1/`: mode flag, unclosed-think / control-token drops; 4.53B tokens, 4.22B loss tokens; OpenThoughts3 -65 %, hygiene check clean, packing sim 100 % kept), the CH group points there: [`datasets.md`](datasets.md) §6.1.
- Mass synthetic-data generation on the main run's buffer nodes (low-priority pool runs on excluded nodes, placement guard + yield, tranche-1 plan): [`synthgen_mn5.md`](synthgen_mn5.md).

**Todo list for review (2026-12-16)** (status per area, the new capability-evaluation → blind-spot loop, data / anneal / RL / release items with priorities and owners): [`todo.md`](todo.md).

**DSpark drafter for the 84B, trained before RL** (design from DeepSeek DSpark / DFlash / EAGLE-3, token-ids-only data + online hidden states from a vLLM extract_hidden_states server, pool runs, `method: dspark` serving, rollout-server flag and drafter hot-swap): [`drafter.md`](drafter.md) part II.
- Anneal readiness (2026-12-16): main-run decay to 10T config, mix manifest gate, token ledger, preflight, fresh views job, P0.5 sets: [single_phase_anneal.md §7.0](single_phase_anneal.md), [data_plan_overview.md §2.2](data_plan_overview.md), [anneal_data_collection.md](anneal_data_collection.md).
- Synthetic-data generation unified into typed, schema-checked plans (`oellm_autoexp/synthgen`, `synthgen.py`), pushback / premise behaviour generators: [synthgen_unification.md §10](synthgen_unification.md).
- FP4 (NVFP4 / MXFP4) expert serving on H100 + matching QAT: [`fp4_serving.md`](fp4_serving.md).
- 2T cooldown with ~20 % chat / agentic data: G4 chat audit, masked-view ledger, generation budget, 128/256-node schedules: [cooldown_2t_plan.md](cooldown_2t_plan.md).
- Capability evaluation → failure taxonomy → data blocks (capeval: base / chat / think / nothink conditions, held-out tool envs, guarded low-priority pool runs, `failure_taxonomy.py`): [`blind_spots.md`](blind_spots.md).
- 2T cooldown prerequisites (masked views in the mix builder + view job, 64-shard fleet plan + merge, `--placement yield_only`): [cooldown_2t_plan.md](cooldown_2t_plan.md) §7.
- 2T-cooldown item pools (pre-sharded `_items_cool2t`, spec prompts, seed-only Dolci seeds, decon / held-out / MinHash filters) and the fleet plan `cool2t_v1.yaml`: [cool2t_items.md](cool2t_items.md).
- Teacher-designed, sandbox-validated tool-session families for B5 (data tasks, synthetic repos, web + MCP, designed API domains, recovery + planning; `synthgen/sessfam`, `cool2t_v1.yaml` tag `sessfam`): [session_families.md](session_families.md).
- cool2t written-prompt probe, export near-dup / safety-judge / train_turns steps, pushback + premise probes (12-17): [cool2t_items.md](cool2t_items.md) §8.
- Mistral 5 Flash Preview as second teacher + cross-family judge (licence, MN5 env, plan teacher_mix, typed judge entries, CrossJudgeStep; 12-18): [teacher_mistral5flash.md](teacher_mistral5flash.md).
