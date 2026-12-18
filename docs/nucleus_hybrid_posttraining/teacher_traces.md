# Distillation traces from self-hosted teachers

Part of the post-training plan ([`README.md`](README.md) §5.2 B2/B5/B6, §11 item 6). Written 2026-12-10.
Code: `oellm_autoexp/traces/`, CLI `scripts/posttrain/traces/traces.py`, configs `config/posttrain/traces/`,
tests `tests/unit/traces/`.

**User decisions (2026-12-10):**
- Teachers: DeepSeek V4.1 Flash, the latest large GLM, Kimi K3.1 Pro and MiniMax M4.
- Self-hosted only. No external APIs. Weights come from Hugging Face.
- Traces are generated in English and post-translated.
- The pipeline follows the accepted design: pool → decontamination → difficulty from our pass@k → diversity →
  adaptive multi-teacher sampling → verification → most-learnable correct trace → ChatML.
- Agentic traces come from our own RL environments.

Markers: **[V]** means verified (measured, or read from the source); **[est.]** means an estimate.

---

## 1. Teachers

### 1.1 What exists on Hugging Face [V, HF API 2026-12-10]

| teacher | HF repo (revision = `main` sha) | weights | architecture | params total / active | native format | context | thinking / tool format |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `08c8657f02291e11b6f6b63e0e16014f8e748518` | 510.3 GB, 84 files | `DeepseekV41ForCausalLM`: 40 layers, 384+1 experts (6 active), CSA2 sparse attention, **Engram 196B** | 552B backbone (+196B Engram) / 8B prefill, 16B decode | FP8 (block 32×32, ue8m0 scales), **MXFP4 experts** | 1M (YaRN ×16 over 64k) | `<think>`; `thinking_mode`, `reasoning_effort` 1-100 (default 75); DSML tool calls |
| GLM (latest large) | `zai-org/GLM-5.3` @ `ba32f8c19c8738e2c57c71798c601d477a7bf844` | 755.7 GB, 156 files | `GlmMoeDsaForCausalLM`: 78 layers, 256+1 experts (8 active), MLA + DSA | 743B / 39B (recipe; the card gives none) | FP8 e4m3, block 128 | 1M | always `<think>`; `reasoning_effort` low/high/max; XML `<tool_call>` with `<arg_key>/<arg_value>` |
| Kimi K3.1 Pro | `moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16` | 1561.4 GB, 112 files | `KimiK31ForConditionalGeneration`: 93 layers, 69 KDA linear + 24 gated DSA, 896+2 experts (16 active) | 2.8T / 104B | **MXFP4 experts** (QAT), rest BF16 | 1M | XTML channels (`think` / `response`), Python encoder (no Jinja); `reasoning_effort` |
| MiniMax "M4" | **no weights.** `MiniMaxAI/MiniMax-M4` returns 404. Announced 2026-12-03 as API-only; weights "soon" (GitHub README, press). | – | – | (2.74T / 66B per README) | – | – | – |
| ↳ stand-in: MiniMax M3.1 Flash | `MiniMaxAI/MiniMax-M3.1-Flash` @ `ce7f4df87d2e05262f5775f373dac4772f134041` | 252.4 GB, 74 files | `MiniMaxM3SparseForConditionalGeneration`: 60 layers, 128+1 experts (4 active), GQA + MSA block-sparse | ~428B / ~23B | MXFP8 dense, **NVFP4 experts** (QAT) | 1M | `<mm:think>`; `reasoning_effort`; `]<]minimax[>[<tool_call>` + `<invoke>` |

| Inkling 2 Small (added 2026-12-18) | `thinkingmachines/Inkling-2-Small` @ `885d78bfca61a7e9a498e33cfa7ad35850533b8c` (NVFP4; MXFP8 repo: 622.8 GB) | 393.5 GB, 43 files | `Inkling2ForConditionalGeneration`: 48 layers (40 sliding-window + 8 global, relative-bias attention), 384 experts (8 active), bundled DSpark speculator, 23-layer ViT | 594B / 17B | **NVFP4 experts** (layers 40-47 MXFP8), BF16 rest; Hopper: W4A16 | 1M | native block format (`<|content_thinking|>`, `<|content_invoke_tool_json|>`); effort 0-0.99 (none ... xhigh), effort 0 = no thinking |
| Mistral 5 Flash Preview (added 2026-12-18, **NOT USED**: licence) | `mistralai/NemoChonk-Flash-422B-A24B-Preview` @ `418b84aa0a1f4c912fe220f544f515a44b259389` | 258.3 GB, 19 files (Mistral consolidated format) | 92 sublayers: 40 GDP linear attention + 12 sparse MQA, 512+1 experts (10 active), MTP depth 3, vision encoder | 422.1B / 24.1B | BF16 trunk, **MXFP4 experts** | 1M | `[THINK]`; `reasoning_effort` low/high/max (no off); `[TOOL_CALLS]name[ARGS]{json}` |

- **Teacher mix (2026-12-18): DeepSeek-V4.1-Flash + Inkling 2 Small.** Inkling 2 Small is the second generation
  teacher and the cross-family judge / verifier: [`teacher_inkling2small.md`](teacher_inkling2small.md).
- **Mistral 5 Flash is NOT USED** (the user dropped it on 12-18 for its US$1B / derivative-works clause); its entries
  and code stay for reference: [`teacher_mistral5flash.md`](teacher_mistral5flash.md).
- **DeepSeek: use 1017.** It has the same config as V4.1-Flash and newer weights. Its card says "substantial improvements across reasoning, coding, agentic tasks"; the vLLM recipe makes it the default.
- **MiniMax-H3 is not a text model.** It is a text/image → video+audio diffusers pipeline. Its licence also forbids using its outputs to improve other models.

### 1.2 Licences: may self-hosted outputs train our openly released model?

| teacher | licence | output-use clause | verdict |
|---|---|---|---|
| DeepSeek-V4.1-Flash(-1017) | MIT | none (only "the above copyright notice … shall be included in all copies or substantial portions of the Software") | **allowed** |
| GLM-5.3 | "GLM-5.3 License" (MIT-style) | Grant includes "to run, deploy, fine-tune, or otherwise modify the Software and create derivative works". Only condition: a Model-as-a-Service business above **US$10B** revenue needs Z.AI's security review. No output or naming clause. | **allowed** |
| Kimi-K3.1-Pro | "Kimi K3.1-Pro License" (MIT-style) | §2: MaaS above US$20M revenue needs a separate agreement. §3: products with **>100M MAU or >US$20M monthly revenue** must display "Kimi K3.1-Pro". §4 exempts internal use. No distillation ban. | **allowed for us.** Open question: if a distilled model counted as a "derivative work", large downstream users would inherit §3. The licence does not say outputs create derivatives. |
| MiniMax-M3.1-Flash (and M3) | "MINIMAX COMMUNITY LICENSE" | "Permission is hereby granted … to deal in the Software **for non-commercial purposes**". Commercial use of derivatives needs "Built with MiniMax M3" plus a notice, or written authorization above US$20M per year. There is a prohibited-use appendix (military, …). | **legal review needed.** Generating traces is non-commercial research, but whether an openly released student is a "derivative" is unclear. This is the least clean of the four. |
| Inkling 2 Small | Apache-2.0 (card front matter; no LICENSE / NOTICE file in the repo) + the linked TML "Model Acceptable Use Policy" (binds the weights and modified versions; unilateral updates) | none: no output, distillation, revenue or naming clause; the AUP forbids presenting AI output as human-written and harmful-uplift content | **`ok_attribution`**; operational rules (synthetic data labelled, no harmful completions from it) in [`teacher_inkling2small.md`](teacher_inkling2small.md) §2 |
| Mistral 5 Flash Preview (**NOT USED**, dropped 12-18) | "Mistral 5 Ecosystem Open-Weight License" (modified MIT) | none on outputs (only the "AS IS" disclaimer names them). Condition 2: MaaS or > US$1B revenue needs a commercial licence "before using the Model or its derivative works". Attribution notice "2026 - Mistral" on copies of the Model. No AUP. | **`ok_attribution`**; open legal question whether a student is a "derivative work" (then condition 2 would reach > US$1B users of our model). [`teacher_mistral5flash.md`](teacher_mistral5flash.md) §2 |
| MiniMax-H3 | H3 Community Licence | V.3: outputs may not "improve any other artificial intelligence model". | not allowed (and not a text model) |

**Per-teacher exclusion (AI Act review, `docs/aiact/copyright_policy.md` Q12).** Every trace and SFT row carries
`meta.teacher`, `meta.repo` and `meta.revision`, and its SFT `source` is `traces_<teacher>`.
- `traces.py convert --split-by-teacher` writes one SFT source file per teacher.
- `--exclude-teachers minimax_m31flash [kimik31pro]` drops a teacher entirely.
- The SFT mix can therefore leave out MiniMax (and Kimi) traces without regenerating.

The decision is the user's / legal's. MiniMax M4 itself has no licence text yet, because the weights are
unreleased; the quoted MiniMax clauses are those of M3 / M3.1-Flash.

The full licence texts and cards were read from the repos. Copies: session scratchpad `teacher_survey/files/`.

### 1.3 Serving engines

| teacher | our vLLM fork (v0.32, `submodules/vllm`) | upstream vLLM | SGLang | Hopper (H100 / GH200) path |
|---|---|---|---|---|
| DS-V4.1-Flash-1017 | **yes**: `vllm/models/deepseek_v41/`, plus the `deepseek_v41` tool and reasoning parsers | since 0.30. In 0.33, MXFP4 experts run as FP8 on Hopper (#61875); 0.35 adds H100 decode kernels | cookbook since 0.5.21 | **verified in the recipe**: 8×H100 80 GB TP8, `--engram-config '{"cpu_offload":true}'`; minimum VRAM 614 GB |
| GLM-5.3 | architecture yes (via deepseek_v32); the `glm5_next` tokenizer mode is missing (vllm#62424, in 0.34) | ≥ 0.34 | since 0.5.19 | 8×H200 TP8 verified; on H100, 2×8 at TP16; minimum 893 GB |
| Kimi-K3.1-Pro | **no** (only `KimiK3ForConditionalGeneration`) | 0.35.0: "fully servable on Blackwell and MI355X" | 1.0.0 | **none in the recipes.** An MXFP4 MoE through Marlin on Hopper is untested; minimum 1,874 GB |
| MiniMax-M3.1-Flash | M3 architecture only; M3.1 support (#64111, in 0.34) is missing | ≥ 0.34 | cookbook since 0.5.23 | H100/H200 TP8 recipe: NVFP4 experts on Marlin (`--moe-backend marlin`), FP8 KV, `--block-size 128` mandatory |

**DeepInfer** [V, github.com/deepseek-ai/DeepInfer, read 2026-12-10]:
- DeepSeek's own production inference engine: Apache-2.0, released 2026-10-16. It supports one model, DeepSeek-V4.1-Flash (default checkpoint: 1017, the same HF weights, no special format).
- **Hardware:** "NVIDIA SM100 GPUs" (Blackwell) and Huawei Ascend 950. **No Hopper:** H100/H200/GH200 support exists only in unmerged community PRs (#92, #148, #180, #235). FlashMLA dropped its Hopper kernels on 2026-09-30, and Hopper has no FP4 tensor cores.
- **Software:** CUDA ≥ 13.2, torch 2.13 cu132, GCC ≥ 13, built from source (`./build.sh`, vendored DeepEP / DeepGEMM / FlashMLA). No pip package, no official image.
- **No HTTP server:** offline `LLM` API only; OpenAI-compatible servers are only in open PRs #147 and #306. The KV-cache system, PD disaggregation and DP load balancing are "not included in this release".
- **Throughput:**
  - Engram goes through DeepEP and needs NCCL GPU-initiated RDMA.
  - Published figures are Pareto plots on 4 GPUs (prefill) / 64 GPUs (decode); a third party measured ~88k prefill tok/s per B200.
  - Hopper PR #92 measured 4.26k tok/s total on 8×H20 at 64 concurrent requests.
- **Verdict:** it cannot run on MN5 (wrong GPU generation, and 4×64 GB < weights) or officially on JUPITER (sm90; unmerged PRs plus a CUDA 13.2 build, UNVERIFIED). **Use vLLM** (our fork already serves V4.1-Flash). Revisit DeepInfer if Blackwell nodes become available or the Hopper PRs merge. The HF repos named "…DeepInfer…" are a Jetson Thor packaging (`manateelazycat/…`) and a B200 prebuilt (`inferencekey/…`), both irrelevant.

### 1.4 Node counts and throughput

Node sizes: MN5 is 4×H100 64 GB = 256 GB/node; JUPITER is 4×GH200 96 GB = 384 GB/node. The layouts are in
`config/posttrain/traces/teachers.yaml` (`serve:`).

| teacher | GPU-resident weights | MN5 nodes | JUPITER nodes | layout (MN5) | engine | decode tok/s per node [est.] |
|---|---|---|---|---|---|---|
| DS-V4.1-Flash-1017 | ~315 GB (Engram's 196B on CPU) | **2** | 1 (tight), 2 comfortable | DP8 × EP (alt. TP4 × PP2) | our fork | ~2,500 |
| MiniMax-M3.1-Flash | ~252 GB | **2** | 1 | TP4 × PP2, Marlin NVFP4 | vLLM ≥ 0.34 | ~2,000 |
| Inkling 2 Small (NVFP4) | 393.5 GB | **2** | 2 | TP8 = EP8 across the nodes (vLLM refuses PP; TP ≤ 8), 7-token DSpark | vLLM 0.35.0 (the existing teacher env) | ~2,000 [est.] |
| Mistral 5 Flash Preview (NOT USED) | 258.3 GB | **2** | 1 | TP8 (TP only validated), 3-token MTP | Mistral's vLLM fork (precompiled) | ~2,000 [est.] |
| GLM-5.3 (FP8) | ~756 GB | **4** | 3 | TP4 × PP4 | vLLM ≥ 0.34 | ~1,200 |
| Kimi-K3.1-Pro | ~1,561 GB | **8** | 5-6 | TP4 × PP8 | vLLM ≥ 0.35 + a Hopper MXFP4 path (untested) | ~500 |

The throughputs are estimates from active parameters and the published Hopper numbers (DeepInfer PR #92: 4.26k
tok/s per 8×H20). They are to be measured with the first job: `traces.py stats` reports samples, tokens and latency per teacher.

### 1.5 Downloads (user-approved 2026-12-10)

- Downloaded on the JUPITER login node with `snapshot_download(..., revision=<sha>, max_workers=16)`, pinned to
  the revisions above. Script: `dl_teachers.sh`.

| model | size | download time | JUPITER copy | MN5 copy |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 | 510.3 GB | 113 s | see below | `/gpfs/projects/ehpc533/users/korbip/models/DeepSeek-V4.1-Flash-1017` |
| MiniMax-M3.1-Flash | 252.4 GB | 49 s | see below | `…/models/MiniMax-M3.1-Flash` |
| GLM-5.3 | 755.7 GB | 156 s | see below | `…/models/GLM-5.3` |
| Kimi-K3.1-Pro | 1561.4 GB | 246 s | see below | `…/models/Kimi-K3.1-Pro` |
| **total** | **3.08 TB** | | | |

- **MN5 quota before the transfer** (`bsc_quota`): ehpc533 gpfs_projects 320.6 / 341.8 TB, so ~21 TB headroom
  shared with the team. The teachers use 3.08 TB of it.
- **Transfer to MN5:** `hpctransfer.py` failed for every chunk ("Connection closed by UNKNOWN port 65535").
  - Cause: JUPITER is reached only through the workstation's shared ssh ControlMaster (TOTP once). hpctransfer
    opens many sessions on that master, and sshd's MaxSessions refuses them ("Session open refused by peer"),
    so ssh falls back to a fresh login, which fails without TOTP.
  - The transfer therefore runs as a JUPITER-side parallel per-file `rsync`: one mux session per driver, 16
    streams over transfer1-4, `--partial`, resumable. Two drivers run (DS + MiniMax + GLM; Kimi).
  - Driver: `xfer_models_remote.sh`, started from the workstation through an `ssh -R` agent socket.
  - Each model is checked afterwards by a file-list + size comparison on MN5 (`<name>.XFER_OK`).
  - Measured ~230 MB/s with one driver.
  - Resume: re-run `ssh -R <sock>:$SSH_AUTH_SOCK jupiter "SSH_AUTH_SOCK=<sock> bash
    /e/scratch/e-sta-openeurollm/poeppel1/models/xfer_models_remote.sh <names>"`. Finished files are skipped,
    and partial files are continued.
- **JUPITER location:**
  - Downloaded to `/e/scratch/e-sta-openeurollm/poeppel1/models/<name>`.
  - Then copied to `/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2/models/<name>`
    (user request: not purged; group `datasets`), with a file-list + size check.
  - The scratch copy of a model is deleted only after both its data1 copy and its MN5 transfer are verified
    (`move_to_data1.sh`).
- **Status, 2026-12-10 ~10:00.** JUPITER went into maintenance at ~09:50, which interrupted the transfer.
  Below: MN5 file sizes against the HF file sizes; files still in progress are rsync temp files and are not
  counted.

  | model | files complete on MN5 | GB complete / total | remaining GB |
  |---|---|---|---|
  | DeepSeek-V4.1-Flash-1017 | 82/84 | 307.2 / 510.3 | 203.1 |
  | MiniMax-M3.1-Flash | 0/74 | 0 / 252.4 | 252.4 |
  | GLM-5.3 | 0/156 | 0 / 755.7 | 755.7 |
  | Kimi-K3.1-Pro | 62/112 | 863.2 / 1561.4 | 698.2 |

  - All four downloads on JUPITER are complete (file counts and bytes are in `<name>.dl.log`).
  - Only DeepSeek is copied to /e/data1 (verified). `move_to_data1.sh` was still copying when the maintenance
    started, and no scratch copy has been deleted.
- **Resume in the next JUPITER window**, from the workstation, with the MN5 key in the agent
  (`ssh-add ~/.ssh/id_ed25519_marenostrum` and `ssh-add` for the key BSC's transfer hosts accept,
  `poeppel@ml.jku.at`):
  ```bash
  D=/e/scratch/e-sta-openeurollm/poeppel1/models
  # 1. transfers (resumable; finished files skipped; each model verified by file list + sizes -> <name>.XFER_OK)
  ssh -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -R /tmp/poeppel1_xa.sock:$SSH_AUTH_SOCK jupiter \
    "SSH_AUTH_SOCK=/tmp/poeppel1_xa.sock bash $D/xfer_models_remote.sh DeepSeek-V4.1-Flash-1017 MiniMax-M3.1-Flash GLM-5.3" &
  ssh -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes -R /tmp/poeppel1_xb.sock:$SSH_AUTH_SOCK jupiter \
    "SSH_AUTH_SOCK=/tmp/poeppel1_xb.sock bash $D/xfer_models_remote.sh Kimi-K3.1-Pro" &
  # 2. data1 copies; a scratch copy is deleted only after its MN5 transfer is verified
  ssh jupiter "cd $D && setsid nohup bash move_to_data1.sh DeepSeek-V4.1-Flash-1017 MiniMax-M3.1-Flash GLM-5.3 Kimi-K3.1-Pro > move.out 2>&1 < /dev/null &"
  # progress: ssh jupiter "tail $D/xfer.log $D/move_to_data1.log"
  ```
  - The transfer sessions must stay open: they carry the agent socket. Run them in a terminal or tmux on the
    workstation.
  - At ~230 MB/s per driver, the remaining 1.9 TB take ~2.5 h with two drivers.
  - If the copy in /e/scratch was purged, the downloads repeat in minutes: `dl_teachers.sh`, pinned
    revisions; it skips models that have `<name>.DONE`.

---

## 2. Prompt pool

**Schema** (`oellm_autoexp/traces/schema.py`, one JSON line per item):

```json
{"id": "<source>:<row>", "source": "...", "domain": "math|code|science|if|tool|chat|qa",
 "prompt": "...",            // or "messages": [...] or, for agentic tasks, "task": {rl/tasks.py task}
 "verifier": {...},          // an oellm_autoexp.rl.rewards spec: math / code / ifeval / answer / qa / fs_state / calls / ...
 "licence": "...", "language": "en", "meta": {...}}
```

- **Adapters** (`sources.py`; one YAML entry per source: path or HF repo, field names, filters, sample, limit):
  - `math`: answer field, boxed answer from a solution, or an `answer_regex` such as GSM8K's `####`. Proofs and
    answers that are too long are dropped; the RL math suffix asks for `\boxed{}`.
  - `mcq`: options are appended and the letter key goes to the `answer` verifier.
  - `code`:
    - stdin/stdout cases from TACO/APPS `input_output`, code_contests and Nemotron `unit_tests`;
    - `fn_name` cases become asserts;
    - pytest-style `test_*` functions run in our functions mode.
  - `ifeval`: IFEval `instruction_id_list` + `kwargs`, RLVR / IF_multi_constraints ground truth (Python
    literals), mapped onto our checkers.
  - `rl_task`: our RL environment tasks, kept whole for the agentic runner.
  - `chat`: prompt only, no verifier.
- **Skip counts** per reason go into `pool.jsonl.stats.json`.
- **Synthetic items** (`synth.py`):
  - `augment_if`: base prompts plus 1-3 programmatic constraints from our checker set; exact by construction.
  - `generate_problems`: a teacher writes a problem from a seed topic. It is kept only if ≥ 3 of 4 independent
    teacher solutions agree with the proposed answer.

**Sources** [V, HF metadata + cards, 2026-12-10]. We use prompts and reference answers/tests only, never the
datasets' own responses.

| domain | first sources (recommended) | licence | rows | verifier |
|---|---|---|---|---|
| math | `nvidia/Nemotron-Math-v2` (problem / expected_answer columns only); `nvidia/Nemotron-RL-math-OpenMathReasoning`; `project-numina/NuminaMath-1.5` (`question_type=math-word-problem`, no proof/notfound); `SynthLabsAI/Big-Math-RL-Verified` | CC-BY-4.0 (AoPS rows) / CC-BY-SA-4.0 (StackExchange rows); CC-BY-4.0; Apache-2.0; Apache-2.0 (gated) | 347k; 113k; 896k; 251k | math answer |
| code | `nvidia/Nemotron-RL-coding-competitive_coding`; `open-r1/codeforces` (`verifiable`, train split); `likaixin/TACO-verified`; `deepmind/code_contests` | CC-BY(-SA) (the card and the YAML disagree); CC-BY-4.0; MIT; CC-BY-4.0 | 16k; 8.3k; 12.9k; 13.3k | stdin/stdout tests |
| science | `nvidia/Nemotron-RL-knowledge-mcqa`; `TIGER-Lab/WebInstruct-verified` | CC-BY-4.0; Apache-2.0 | 617k; 229k | MCQ letter; short answer |
| IF | `allenai/IF_multi_constraints_upto5`; `nvidia/Nemotron-RL-instruction_following` | ODC-BY | 95k; 46k | IFEval constraints |
| tool | our RL tasks (`rl/synth_fs.py`, mock APIs, offline web); `nvidia/Nemotron-RL-Agentic-*-Pivot-v1` (expected actions); SWE-rebench / SWE-smith task lists | generated; CC-BY-4.0; CC-BY / MIT | – | env verifiers |
| chat | `allenai/WildChat-4.8M` (first user turns); `lmarena-ai/arena-human-preference-140k` | ODC-BY; CC-BY-4.0 | 3.2M; 136k | none (selection by NLL only) |

**Excluded:**
- non-commercial: `KodCode/KodCode-V1`, `facebook/natural_reasoning`, `MegaScience/MegaScience`,
  `Salesforce/APIGen-MT-5k`; the last is also GPT-4 output under OpenAI terms;
- built from BFCL items: `nvidia/When2Call`;
- may not be redistributed: `lmsys/lmsys-chat-1m`;
- the `lcbv5` config of DeepCoder, which consists of LiveCodeBench problems.

**Mappings checked on real data:** `config/posttrain/traces/pool_v0.yaml`, run on 200-row samples of each source
(2026-12-10).

| source | kept / rows | main skip reason |
|---|---|---|
| nemo_omr | 197 / 200 | answer too long |
| numina15 | 74 / 200 | 113 filtered (question type / validity / synthetic), 12 proofs |
| webinstruct | 126 / 200 | 69 non-exact answer types |
| nemo_mcqa | 200 / 200 | – |
| nemo_cc | 100 / 100 | – |
| taco_verified | 59 / 59 | – |
| if_multi | 29 / 200 | IFTrain constraints we cannot check |
| nemo_if | 44 / 200 | IFTrain constraints we cannot check |

**Licence caveat:**
- Most strong math and code sets take their prompts from AoPS, StackExchange (CC-BY-SA), Codeforces, AtCoder
  and similar sites. The datasets are CC-BY/Apache, but the sites' terms are a legal question for the release.
- **Gap:** IF_multi_constraints and the Nemotron IF sets use ~29 IFTrain constraint ids (`copy:*`,
  `first_word:*`, `count:*`, …). Our checker set (`rl/rewards/instruction.py`, owned by the RL track) covers
  the IFEval ids only, so the adapter skips rows with unmapped ids and counts them. The RL track is asked for
  those checkers. On the samples, only 15 % (if_multi) and 22 % (nemo_if) of the rows survive without them.

---

## 3. Pipeline stages

`T="python scripts/posttrain/traces/traces.py"`. Every stage reads and writes jsonl, and the stats go to `<out>.stats.json`.

| stage | command | what it does | scale [est.] |
|---|---|---|---|
| pool | `$T pool --config pool.yaml --out pool.jsonl` | adapters → schema | I/O bound |
| decontamination | `$T decon --refs <eval refs jsonl> ...` (in process) or `decon-export` → `scripts/flag_decontam/run_step.sh scan/finalize` (ROOT = export) → `decon-apply` | Word 13-gram table on the scanner's v3 canonical form; drop if longest run ≥ 25 words or ≥ 50 % of n-grams match. The full refs_v6 (18.6M segments) goes through the existing GPU scanner via a Megatron export (same writer as `build_sft_jsonl.py --decon-export`). A positive control plants eval texts (memory note contamination-negative-claims). | in-process: ~10⁵ items/s/core against a few-million n-gram table; full refs: GPU scan |
| dedup | `$T dedup --workers 32` | exact normalized key, then MinHash (128 perm, char 5-grams) + LSH (16 bands), Jaccard ≥ 0.8. Tool tasks are compared with their workspace + verifier; verifiable sources win. | 5M prompts ~3-4 min on 32 cores |
| embed | `$T embed --backend hf --model /gpfs/projects/ehpc533/users/korbip/models/Qwen3-Embedding-0.6B` | last-token pooling, 512 tokens; `hash` (CPU) for tests | ~3-5k prompts/s per H100 → 5M in ~20-30 GPU-min |
| diversity | `$T cluster --cap 50 --items-per-cluster 200 [--shares ... --total N]` | spherical k-means per domain (torch), at most `cap` per cluster, harder items first; domain shares | 5M × k = 20k: ~5-10 min on one GPU |
| difficulty | `$T shard` + `$T generate --teachers student.yaml --fixed-k 8 --records-subdir student_records`, then `$T difficulty` | Our model's pass@k via vLLM (ambitious export + our fork; `vllm_server.sh`), verified with the RL verifiers. Labels: unsolved (p = 0) / hard (≤ 0.3) / medium (< 0.7) / easy (dropped). | see §7 |
| generation | `$T generate --teachers teachers.yaml --only <teacher> --policy policy_v0.yaml --queue <teacher> --url <teacher>=http://...` | adaptive, resumable, one queue per teacher run; §4 | see §7 |
| score | `$T score --tokenizer <student tok> --student-url http://...` (or `--hf-model`) | convert check + the student's per-token NLL of the assistant part (rendered with Megatron's `render_oellm_chatml`, loss spans → tokens; vLLM `prompt_logprobs`) | prefill only |
| select | `$T select --max-tokens 32768` | per item: correct + convertible + under the length cap → lowest mean NLL (ties within 0.01 → fewer tokens); hard/unsolved items keep up to 2 diverse traces (another teacher, or shingle Jaccard < 0.7) | CPU |
| convert | `$T convert --modes think [nothink]` | normalized SFT messages (`build_sft_jsonl.py` schema, checked with its own `to_conversation`) | CPU |
| translate | `$T translate --config translate_v0.yaml --url <translator>` | §6 | see §7 |

- **Output to SFT:** `build_sft_jsonl.py --source traces_en=<sft_en.jsonl>:messages@w --source traces_xx=...`.
  It runs its own decontamination export, packing and weighting.
- **Metadata for ablations:** every row's `meta` carries:
  - teacher, repo, revision, engine, sampling + seed;
  - verify (reward, info), student_nll, difficulty, selection rank;
  - domain, source, licence, the item's pool meta (cluster, decontam);
  - translation checks.
  Ablations can therefore slice by teacher, difficulty, NLL quantile or language without regenerating.

### 3.1 Style normalization (`convert.py`)

- **Reasoning:** the server's separate field wins. Otherwise inline blocks are moved out: `<think>`,
  `<thinking>`, `◁think▷`, `[THINK]`, `<seed:think>`, `<|begin_of_thought|>`, and a bare closer (the opener sat
  in the prompt).
  - An unclosed block means there is no answer, and the trace is rejected.
  - An empty reasoning block becomes our no-think form.
- **Leaked special tokens** are removed (`<|im_end|>`, `<｜end▁of▁sentence｜>`, MiniMax `]~b]`, …).
- **Identity:**
  - First-person sentences naming a model or lab are removed ("I am Kimi…", "…developed by Moonshot AI").
  - They are kept when the prompt itself asks about that model.
  - A trace whose answer still names DeepSeek / Kimi / GLM / MiniMax / Qwen / OpenAI / … (not in the prompt)
    is dropped.
  - For MiniMax, the teacher config sends a `root` message, so its template does not inject "Your model version
    is MiniMax…".
- **Tool calls** are canonical `{"name", "arguments"}` JSON; unparsable arguments reject the trace.
- **Whitespace:** trailing spaces are stripped and 3+ blank lines collapsed, outside code fences.

---

## 4. Generation runner (`generate.py`)

- **Work dir:** `shards/<shard>.jsonl` (pool items), `queue_<run>/{pending,running,done,failed}` (atomic-rename
  claims, 900 s lease with a heartbeat), `records/<teacher>/<shard>.jsonl` (append-only, one line per sample).
- **Several workers and replicas:** `TeacherConfig.base_urls` takes several replicas (least in-flight routing
  with retries on 5xx and connection errors); `traces.py generate` processes share a queue.
- **Resume:** on claiming a shard, a worker reads every teacher's existing records for its items. A restart, or
  the next teacher, continues where the previous one stopped, and nothing is regenerated.
- **Adaptive sampling** (`config/posttrain/traces/policy_v0.yaml`):

  | label | budget (samples, all teachers) | stop after N verified-correct |
  |---|---|---|
  | easy | 2 | 1 |
  | medium | 4 | 1 |
  | hard | 8 | 2 |
  | unsolved | 12 | 2 |
  | none | 4 | 1 |

  - Rounds of 2 samples go out as one request with `n=2` (shared prefill).
  - The teacher of each round is chosen by Thompson sampling on its verified success rate per domain, divided
    by its relative cost.
  - Hard items skip teachers that already have a correct trace, while others are available (diversity).
- **Teachers usually run one after another** (each holds its nodes). Pass 1 uses the cheapest strong teacher (DS
  V4.1 Flash) on everything. The later teachers then only see the items that still lack correct traces, plus
  the hard items that want a second, different trace.
- **Record:** id, item_id, teacher, repo, revision, engine, endpoint, round, sample_idx, seed, sampling,
  messages, content, reasoning, tool_calls (or conversation + tools for agentic samples), finish_reason, usage,
  timing, verify, domain, source, difficulty, licence.
- **MN5 job:** `scripts/posttrain/traces/teacher_job_mn5.sh` (prepared, not submitted).
  - Starts the multi-node vLLM server from `teachers.yaml` `serve:` (TP×PP over `--nnodes`, or DP×EP with
    headless ranks).
  - Waits for `/v1/models`, then runs `GEN_WORKERS` generator processes on the head node.
  - It is safe to re-submit: the queue lease returns unfinished shards.

## 5. Agentic traces (`agentic.py`)

The teacher plays inside our RL environments: the tools, sandbox, offline web, mock APIs and verifiers of
`oellm_autoexp/rl`, through `rl.episode.EpisodeRunner` unchanged. `TeacherInterface` translates in both
directions:

- **To the teacher:** our conversation becomes OpenAI messages. The `<tools>` block becomes native `tools=`;
  assistant turns become `content` + `reasoning_content` (interleaved thinking) + `tool_calls` with ids; tool
  turns become `role: tool` with matching `tool_call_id`. The teacher therefore sees its own chat template and
  native tool format, and the server's tool parser structures its calls.
- **Back:** the structured reply is rendered as our assistant text (`<think>…</think>` + `<tool_call>` JSON).
  The runner then parses it with our parser and executes it with our tools.
- **Result:** the trace carries real tool results in our format.

The reward is computed on the live workspace, as `OellmToolUseAgent` does. A sample counts as correct when
reward ≥ threshold and it has no invalid calls.

## 6. Post-translation (`translate.py`)

**Translator: EuroLLM-22B-Instruct-2512** (`utter-project/EuroLLM-22B-Instruct-2512`, Apache-2.0).
- It covers all 24 official EU languages, including the low-resource ones (ga, mt, et, lv, lt).
- It fits on one MN5 node (~45 GB bf16, TP2 or DP), which is 10-20× cheaper per token than a 500B teacher.
- Its licence puts no condition on outputs.
- Rows that fail validation are retried with DeepSeek-V4.1-Flash (MIT, already served for generation).
- Alternatives considered:
  - Qwen3-235B-A22B-Instruct-2507: Apache-2.0, strong, 4× the cost.
  - Tower+: CC-BY-NC-SA, excluded.
  - TranslateGemma: Gemma terms on derivatives, excluded.
  - NLLB / MADLAD: sentence-level, break Markdown and LaTeX; NLLB is NC.
- Before the full run: A/B EuroLLM vs DS-V4.1-Flash on 200 rows per language (back-translation chrF + a native
  spot check).

**What is translated:**

| part | default | why |
|---|---|---|
| user prompt(s) | translated | the model must understand the target language |
| final answer (assistant `content`) | translated | the model must answer in the target language |
| reasoning | kept English for 95 %; translated for a seeded 5 % (`reasoning: fraction`, `reasoning_fraction: 0.05`; was 25 % before the hub review) | The reasoning is 80-90 % of the tokens, so this is the main cost lever. English reasoning keeps accuracy, and English `<think>` → native answer (a **bridge** row, `meta.translation.format`) is what fixed the hub's `/think` language drift; translated `<think>` was its worst source ([`posttraining_hub_review.md`](posttraining_hub_review.md) §4.6). Ablate 0 / 25 %. `bridge_note: true` appends "The user wrote in X, so I will answer in X." to the English reasoning (off by default). |
| tool calls, tool results, system prompts with tool schemas | never | real tool output; JSON must stay exact |
| IF items | not translated | constraints (keywords, word counts) are language-specific |

**Protected spans** are replaced by `⟦P<n>⟧` placeholders and restored byte-identically:
- fenced and inline code;
- LaTeX (`$…$`, `$$…$$`, `\[…\]`, `\(…\)`, `\begin{env}…\end{env}`, `\boxed{…}`);
- `<tool_call>`, `<tool_response>` and `<answer>` blocks;
- URLs, e-mail addresses and file paths;
- numbers.

Long texts are translated in paragraph chunks.

**Validation:**
1. Every placeholder comes back exactly once, so the protected spans are identical.
2. The verifier still accepts the translated final answer (math/answer specs; code: its block is protected).
3. Language ID of the prose matches the target. fastText `lid.176` is used when present; it is not on MN5, and
   the 0.9 MB `lid.176.ftz` needs approval. Otherwise a stop-word/script heuristic is used.
4. The length ratio lies in [0.5, 2.2].
4b. Per-language Unicode script whitelist (`script_check`, prose outside protected spans): letters only in the
   language's script (Latin; Greek for el; Cyrillic for bg / uk) or in a script the source already has; no word
   mixing two scripts unless the source has it (the mid-word slips document-level LID misses); at most
   `max_foreign_letters` (2) Latin letters outside the language's alphabet that the source lacks.
4c. Manual spot check: in ga / mt / is / et (`spot_check_languages`) a seeded 2 % of the rows, and at least one per
   language and run, get `meta.translation.spot_check = true`; a native speaker reads them before the set enters a
   mix (the hub's Irish synthetic data was gibberish).
5. Optional back-translation chrF, run on a 2-5 % audit sample.

Failures are counted per reason.

## 7. Compute estimate for 1M selected traces [est.]

**Assumptions:**
- 1M traces ≈ 0.85M items (hard items keep 2).
- ~3 samples per item with early stopping.
- ~6k output tokens per sample at `reasoning_effort` ~60 (DS report: 60-80 gives most of the accuracy at
  < ½ the tokens of max).
- That is **≈ 15B generated tokens**. Throughputs are from §1.4.

| teacher (alone) | node-h | GPU-h |
|---|---|---|
| DS-V4.1-Flash-1017 | 1.7k | **6.7k** |
| MiniMax-M3.1-Flash | 2.1k | 8.3k |
| GLM-5.3 | 3.5k | 13.9k |
| Kimi-K3.1-Pro | 8.3k | 33k |
| **mix 50 / 15 / 25 / 10** (DS / MiniMax / GLM / Kimi) | 2.9k | **≈ 11.4k** |

| other stage | GPU-h |
|---|---|
| student pass@k: 1M prompts × k=4 × 2.5k tokens on the 84B (~4k tok/s/node) | ~2.8k |
| NLL scoring: ~2M candidate traces × 7k tokens of prefill | ~0.3k |
| translation: 23 languages × prompt + answer (~1k tokens) with EuroLLM-22B | ~2.2k per 6 languages; ×4 for 23 |
| translation with 25 % reasoning share | ×2.5 |
| embeddings / dedup / decontamination | < 0.1k |

**Total for a 4-teacher mix, 6 languages:** ≈ 17k GPU-h. With DS-V4.1-Flash only (~6.7k): ≈ 12k.
- Kimi-K3.1-Pro is 5× the cost per sample and has no verified Hopper path. Use it only for items the cheaper
  teachers leave unsolved, if at all.
- ehpc533 compute is at 103 % (`bsc_acct`, 12-09), so the hours must come from the BSC request or JUPITER.

## 8. Tests and smoke

**Unit tests** (`tests/unit/traces/`, CPU; 39 passed, 2026-12-10):
- schema and adapters: math, code (stdin/stdout, fn_name, pytest-style, nested Nemotron fields), IFEval mapping
  incl. Python-literal ground truth, MCQ, RL tasks;
- decontamination: n-gram matching + positive control, and the Megatron export round trip with our tokenizer;
- exact and near dedup; k-means / cluster caps / balancing; hash embeddings;
- adaptive sampling against a mock teacher: budgets, early stop, resume without regeneration, a second teacher
  that continues and diversifies, student pass@k → difficulty, queue lease re-claim;
- an agentic episode through `rl.EpisodeRunner` with native tool calls and an fs_state reward, plus its conversion;
- verification: math / IF / chat, code in the rlimit sandbox;
- NLL loss masks with the real tokenizer and the vLLM `prompt_logprobs` format;
- selection rule: NLL, tie → shorter, length cap, convert rejects, 2 diverse traces for hard items;
- conversion and style normalization; `build_sft_jsonl.py` accepts the output;
- translation: span protection round trip, mock translator, every validation failure mode, domain filter, IF
  augmentation, synthetic-problem parsing;
- the HTTP client against a real local server: `n`, both reasoning field names, tool calls, retry on 503, no
  retry on 400.

**End-to-end smoke** (`scripts/posttrain/traces/smoke_e2e.py`, 2026-12-10). Setup: the workstation GPU
(RTX 3090 Ti, shared via flock), teacher stand-in Qwen3-1.7B (thinking) and student stand-in Qwen3-0.6B, both
behind `hf_openai_server.py`.

Inputs:
- 136 GSM8K train rows, with 15 GSM8K test items planted as the positive control and one duplicate;
- 40 TACO-verified stdin/stdout problems;
- 40 Dolci chat prompts, plus 40 more with programmatic IF constraints;
- 30 synthetic file-system tool tasks (`rl/synth_fs.py`).

| stage | result |
|---|---|
| pool | 286 items (math 136, code 40, chat 40, IF 40, tool 30) |
| decontamination | **15/15 planted GSM8K-test items caught**. Before the fix it was 14/15: the math suffix diluted the matched fraction of a 22-word item. Prompt and reference are now matched separately. |
| dedup | 1 exact + 9 near duplicates |
| cluster caps (6 per cluster) | 169 items |
| student pass@4 (688 samples, 490 s) | unsolved 64, hard 12, medium 18, easy 54 (dropped), none 24 → 121 items |
| generation, adaptive (274 samples) | 203 of 274 hit the 1,536-token cap ("length"). The 1.7B thinks long. These samples are unverifiable and rejected ("empty answer"), which the stage reports. Verified correct: math 31, tool 9 (agentic episodes through `rl.EpisodeRunner` with real tool results), IF 4, code 0; 8 chat samples acceptable. |
| score | student NLL on CPU (`--hf-model`, 49 samples) |
| select | 44 traces for 89 items; 8 hard and 16 unsolved items got traces; ties → shorter; 3 convert rejects (malformed tool call, empty answer) |
| convert | 44 SFT rows (math 26, chat 8, tool 6, IF 4), accepted by `build_sft_jsonl.py`; `--split-by-teacher` files written |
| translate (MN5 alogin2 GPU 3, vLLM fork env, Qwen3-4B as translator, de + fr, 16 rows) | **19 of 32 pass every check.** Examples: math answer `\boxed{19}` re-verified, LID de 0.48 / fr 0.66, length ratio 1.05-1.09. The 13 failures all lost a placeholder ("placeholders lost in translation"): the 4B model drops `⟦Pn⟧` markers. The production translator (EuroLLM-22B) still has to be measured. |

**Known limitation.** `\text{…}` inside protected LaTeX stays English, e.g. `\text{Knockouts in the first round}`.
An option to translate `\text{}` contents separately is a possible follow-up.

**MN5 vLLM API probe** (`vllm_api_probe_mn5.sh`, alogin2 GPU 3, our fork's env, Qwen3-0.6B) checked these
assumptions:
- chat `n=3`;
- reasoning returned in `message.reasoning` (the new field name; the client reads both);
- hermes tool calls parsed to `{name, arguments}`;
- completions with token-id prompts + `prompt_logprobs=0` return the logprob of each prompt token; the student
  NLL path works (mean 1.90 over 16 loss tokens).

## 9. Open decisions and next steps

1. **MiniMax:** M4 has no weights. Use M3.1-Flash (downloaded, 252 GB) only after a legal review of its
   "non-commercial purposes" grant, or wait for the M4 weights and their licence.
2. **Kimi-K3.1-Pro:** 1.56 TB, 5× the cost per sample, and no verified Hopper path. Decide whether to keep it
   (only for items left unsolved), or delete the MN5 copy to free 1.56 TB of the shared quota.
3. **Engines on MN5:**
   - DS-V4.1-Flash runs in our fork.
   - GLM-5.3 / M3.1-Flash / Kimi-K3.1 need an upstream vLLM ≥ 0.34/0.35 env, built from offline wheels on the
     workstation like `wheels_vllm032`. JUPITER needs an aarch64 vLLM 0.35 image (`vllm/vllm-openai:v0.35.0` has arm64).
   - First job: DS-V4.1-Flash on 2 nodes (`teacher_job_mn5.sh`) on ~2k pool items, measuring tok/s/node and
     accuracy at reasoning_effort 60 vs 75.
4. **Translator download:** EuroLLM-22B-Instruct-2512 (~45 GB) + fastText `lid.176.ftz` (0.9 MB). Needs approval.
5. **Prompt licences:** the AoPS / StackExchange / contest-site provenance of the strong math and code sets.
6. **IFTrain checkers** in `rl/rewards/instruction.py` (RL track).
7. **Language list** and the reasoning-translation share (plan §11 item 4).

Serving env (upstream vLLM 0.35.0, separate from our fork), smoke tests and multi-node serve commands: [`teacher_serving.md`](teacher_serving.md).

DeepInfer on Hopper (feasibility, the community SM90 PRs, real-weight vLLM slice benchmarks on H100, DSpark measurements, why not to port it): [`deepinfer_hopper.md`](deepinfer_hopper.md).
