# 600M/6B throughput on Clariden

Short runs of `config/experiments/swagatam/alps/engram_scaling/600m_6b.yaml`, before that file was switched to MoonEP and global batch 1024. The commands are in `config/experiments/swagatam/alps/runs/600m_6b_tflops.txt`. Logs are under `output/tflopstest/`. Each job is 50 iterations on the normal partition with a 1 hour wall. Iterations 1–2 are the Gated DeltaNet Triton autotune and are left out of the rates below. Steps 3–20 are the flat region. Several NCCL runs then slow down; the MoonEP runs do not.

Container and code match the Qwen3.5-35B-A3B notes in `docs/qwen3.5_35B_A3B_clariden_throughput.md`: Megatron-Core from `submodules/Megatron-LM` (`oellm/v0.19-hybrid`), launcher `pretrain_hybrid.py`. Clariden GH200s, 4 GPUs per node, about 95 GiB visible. Expert parallel is 4 and stays inside the node (NVLink). Cross-node HybridEP and DeepEP are not used. Both want GPU-initiated RDMA, and Clariden's inter-node network is Slingshot.

## Model

Pure MoE baseline unless a row says rho 80. Hidden 1280, 48 layers, pattern `(LELELE*E) × 6` (18 Gated DeltaNet, 6 attention, 24 MoE). Gated DeltaNet is 10 × 128 key and 20 × 128 value. Attention is 20 heads of 128, GQA 2. Expert width 640, 96 experts, top-4, one shared expert of the same width. Tied embedding, vocab 262144. Active backbone 598,093,520. Sequence 4096. Muown, learning rate `1e-3`, weight decay 0. Recompute off. Data is `datamix4-per-split.json`. The token map is the compressed one, `engram_token_map_256k.npy`. The keep-accents map was not used in these probes.

Rho 80 keeps that backbone and sets 76 experts, `engram_table_size=576194`, and two Engram banks: `LENLELE*ELELELE*ELELELE*ENLELELE*ELELELE*ELELELE*E`.

Tensor, pipeline, and context parallel are 1. Expert parallel is 4. On one node Megatron's data-parallel size is 4 and there is one copy of each expert. Each added node is another expert replica. Global batch 256, 512, and 1024 on 1, 2, and 4 nodes keep the same tokens per GPU at micro-batch 2 (32 micro-batches per step). Global batch 128 on one node is 16 micro-batches.

## Dispatchers

| Name | Settings | What it does here |
| --- | --- | --- |
| NCCL all-to-all | `moe_token_dispatcher_type=alltoall` | NCCL send/recv, then a separate permute, then the grouped GEMM. Shared-expert overlap off. |
| MoonEP | `moe_token_dispatcher_type=flex`, `moe_flex_dispatcher_backend=moonep`, `moe_flex_dispatcher_num_sms=64`, `moe_shared_expert_overlap=true` | Dispatch writes tokens straight into expert order, and the grouped GEMM runs on that buffer. Shapes are fixed for the step, so the host does not sync once per layer. A hot expert is copied over NVLink into a prefetch slot. `MOONEP_MULTICAST=0` because a 4-GPU GH200 node has no NVLink multicast. `PYTHONPATH` prepends `/capstor/store/cscs/swissai/a0248/users/swagatam/pylibs_moonep_pkg`. |

MoonEP replaces the routed-expert GEMMs, so its checkpoints are a different layout from the NCCL runs. A training job has to start on the dispatcher it will keep.

On one node the exchange never leaves NVLink. The NCCL path still pays for the permute and for the gap before the grouped GEMM. That is the early gap of about one second a step. `moe_shared_expert_overlap` is on only for the MoonEP rows, so a part of that gap is the shared expert running during the dispatch. The larger gap is the later NCCL slowdown: those steps drift from about 13 s toward 16 s, and the MoonEP steps stay at about 12 s through the logged range.

## Micro-batch 4 does not fit

Every micro-batch 4 job died on the first step. Extra nodes do not help: global batch grew with the node count, so each GPU still ran micro-batch 4. PyTorch was already holding about 64–67 GiB of 95 GiB, and the failing allocation was 16 GiB with about 11–16 GiB free.

| Model | Nodes | Global batch | Dispatcher | Job | What happened |
| --- | --- | --- | --- | --- | --- |
| Pure MoE | 1 | 256 | NCCL | 4175145 | Triton out of memory in the Gated DeltaNet backward autotune (`chunk_bwd_dqkwg`) |
| Pure MoE | 1 | 256 | MoonEP | 4175146 | NCCL `cuMemAlloc` failed before a step was logged |
| Pure MoE | 2 | 512 | MoonEP | 4175147 | Step 1 at memory 0.98, then a 16 GiB allocation failed |
| Pure MoE | 4 | 1024 | MoonEP | 4175149 | Same 16 GiB allocation, about 13 GiB free |
| Rho 80 | 1 | 256 | MoonEP | 4175156 | Same 16 GiB allocation, about 16 GiB free |
| Rho 80 | 2 | 512 | MoonEP | 4175159 | NCCL `cuMemAlloc` failed |
| Rho 80 | 4 | 1024 | MoonEP | 4175160 | Step 1 at memory 0.97, then the 16 GiB allocation failed |

## Micro-batch 2

Memory is the fraction of the 95 GiB device reported by Megatron. Throughput is Megatron's `TFLOP/s/GPU`. Tokens/s is per GPU.

### Steps 3–20

| Model | Nodes | Global batch | Dispatcher | Job | Step | TFLOP/s per GPU | Tokens/s per GPU | Memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pure MoE | 1 | 256 | NCCL | 4175144 | 13.3 s | 118 | 19,800 | 0.78 |
| Pure MoE | 1 | 128 | NCCL | 4175368 | 6.8 s | 115 | 19,200 | 0.78 |
| Pure MoE | 1 | 256 | MoonEP | 4175327 | 12.1 s | 129 | 21,600 | 0.75 |
| Pure MoE | 2 | 512 | NCCL | 4175329 | 13.5 s | 117 | 19,500 | 0.74 |
| Pure MoE | 4 | 1024 | NCCL | 4175331 | 13.6 s | 116 | 19,300 | 0.71 |
| Pure MoE | 4 | 1024 | MoonEP | 4175558 | 12.4 s | 127 | 21,200 | 0.69 |
| Rho 80 | 1 | 256 | NCCL | 4175332 | 13.3 s | 118 | 19,600 | 0.79 |
| Rho 80 | 4 | 1024 | MoonEP | 4175574 | 12.2 s | 129 | 21,500 | 0.68 |

Global batch 128 does not change the per-GPU rate. The step is about half as long because the step has half the tokens. Against the 230M pure MoE at the same batch, one node, micro-batch 2, expert parallel 1 (`engram_230m_2b3_E96_rho100_N1_clariden`, around iteration 9000): 14.4 s, 24 TFLOP/s, 9,100 tokens/s. The 600M step at batch 128 is 6.8 s and 115 TFLOP/s. The GEMMs are wider (hidden 1280 and expert width 640, against 640 and 320) and expert parallel 4 leaves 24 experts on a GPU instead of all 96.

Two and four NCCL nodes hold 98% and 97% of the one-node NCCL token rate. Four-node MoonEP holds 98% of the one-node MoonEP rate (21,200 against 21,600). Rho 80 matches pure MoE. The Engram tables move one-node memory from 0.78 to 0.79.

### Later steps

NCCL drifts after roughly step 25. MoonEP stays flat for as far as the log goes. The 4-node MoonEP logs were read at step 27; the 4-node NCCL log at step 47; the batch-128 log at step 49. The finished jobs ran all 50 steps.

| Job | Last logged step | Last 10 steps | Memory |
| --- | --- | --- | --- |
| Pure MoE, 1 node, NCCL, batch 256 | 50, finished | 15.8 s, 100 TFLOP/s, 16,700 tok/s | 0.78 |
| Pure MoE, 1 node, NCCL, batch 128 | 49 | 8.4 s, 94 TFLOP/s, 15,700 tok/s | 0.78 |
| Pure MoE, 1 node, MoonEP, batch 256 | 50, finished | 12.2 s, 129 TFLOP/s, 21,600 tok/s | 0.75 |
| Pure MoE, 2 nodes, NCCL, batch 512 | 50, finished | 16.0 s, 98 TFLOP/s, 16,400 tok/s | 0.74 |
| Pure MoE, 4 nodes, NCCL, batch 1024 | 47 | 16.2 s, 97 TFLOP/s, 16,200 tok/s | 0.71 |
| Pure MoE, 4 nodes, MoonEP, batch 1024 | 27 | 12.2 s, 128 TFLOP/s, 21,400 tok/s | 0.69 |
| Rho 80, 1 node, NCCL, batch 256 | 50, finished | 15.5 s, 102 TFLOP/s, 16,900 tok/s | 0.79 |
| Rho 80, 4 nodes, MoonEP, batch 1024 | 27 | 12.1 s, 131 TFLOP/s, 21,700 tok/s | 0.68 |

## What the training config took from this

`600m_6b.yaml` was then set to the 4-node MoonEP point: micro-batch 2, global batch 1024, expert parallel 4, `moe_shared_expert_overlap`, `MOONEP_MULTICAST=0`. The 50-token budget is 7,130 steps (29,905,387,520 tokens, 50.00 per the 598,093,520 active parameters). At the 12.2 s MoonEP step that is about 24 hours of stepping. The real pure-MoE and rho 80 runs that followed, with the keep-accents map and the architecture metrics on, stepped at about 12.6 s, which is about 25 hours. A 12 hour allocation covers about 3,400 of the 7,130 steps.

Rho 80 can use that same layout. Its two-bank table size stays 576,194. The consolidated one-layer size that holds both banks is 1,152,420, in `600m_6b_consolidated_keep_accents.yaml`.
