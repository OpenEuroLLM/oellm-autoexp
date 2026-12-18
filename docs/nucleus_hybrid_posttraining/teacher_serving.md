# Teacher serving env (upstream vLLM 0.35.0 on MN5)

Written 2026-12-10. The models, their sizes and the node counts are in
[`teacher_traces.md`](teacher_traces.md).

## The env

This is a separate runtime. It never touches our fork's env (`setup_vllm_uv.sh`, `/tmp/oellm_vllm032_*`,
`submodules/vllm`):

- **Wheels.** `/gpfs/projects/ehpc533/users/korbip/hybrid_v019/wheels_vllm035`: 202 wheels, 3.9 GB, for cp312
  manylinux x86_64. They resolve completely offline. The pins (`uv pip compile`, py3.12, manylinux_2_39) were
  downloaded on the workstation with `pip download`; the workstation copy was then deleted.
  - Versions: vllm 0.35.0, torch 2.14.0, triton 3.8.0, flashinfer-python 0.7.6.post1.
  - No `flashinfer-cubin` exists for 0.7.6, so FlashInfer kernels JIT-compile on first use. The cache goes to
    `$FLASHINFER_WORKSPACE_BASE`.
- **Install.** `source scripts/korbi/vllm/setup_vllm_teacher.sh` inside the training image. It creates a
  node-local venv `/tmp/oellm_vllm035_teacher_<wheel-list hash>`, with no image site-packages and PYTHONPATH
  unset, and exports `$TEACHER_PY`. A first install takes about 2-3 min.
- **Configs + tokenizers** of all three teachers, at the pinned revisions:
  `/gpfs/projects/ehpc533/users/korbip/hybrid_v019/teacher_configs/{MiniMax-M3.1-Flash,GLM-5.3,Kimi-K3.1-Pro}`.
  The weights go to `/gpfs/projects/ehpc533/users/korbip/models/<name>` (transfer in progress, see
  teacher_traces.md). On 12-10 the Kimi dir there has 77 files and no tokenizer files yet.

## Smoke test (alogin2, one GPU, dummy weights)

`scripts/posttrain/infer/teacher_smoke.sh <log> <gpu> <config dir> --layers 2` loads the real config and
tokenizer with `load_format=dummy`. The decoder is cut to 2 layers, along with every per-layer list in the
config. It then runs a chat request through the model's own chat template.

| teacher | result (2026-12-10) |
|---|---|
| MiniMax-M3.1-Flash (`MiniMaxM3SparseForConditionalGeneration`, MXFP8 dense + NVFP4 experts) | **PASS**: engine up 156 s, 16 tokens generated |
| GLM-5.3 (`GlmMoeDsaForCausalLM`, FP8) | **PASS**: engine up 336 s, 16 tokens generated |
| Kimi-K3.1-Pro (`KimiK31ForConditionalGeneration`, MXFP4 experts) | **PASS**: engine up 41 s, 16 tokens generated. The first try failed: Kimi's remote-code tokenizer needs a writable `HF_HOME`, which the setup script now sets. |

These runs prove the env, the architectures, the quantized kernels as instantiated on H100, and the
tokenizers. They do not prove full-scale loading, multi-node pipeline parallelism or output quality.

## Serve commands (need compute nodes; not run)

MN5 has 4 x H100 64 GB per node. Use TP4 inside a node and PP across nodes (node counts from teacher_traces.md).
vLLM 0.35 runs multi-node with its MP backend: the same command on every node, with `--nnodes`, `--node-rank`
and `--master-addr`, and `--headless` on ranks > 0.

```bash
# inside the training image on each node of the allocation; HEAD = first node's hostname
source scripts/korbi/vllm/setup_vllm_teacher.sh
M=/gpfs/projects/ehpc533/users/korbip/models/MiniMax-M3.1-Flash      # 2 nodes: TP4 x PP2
R=$SLURM_NODEID; H=$( [ "$R" = 0 ] || echo --headless )
$TEACHER_PY -m vllm.entrypoints.cli.main serve $M --trust-remote-code --served-model-name teacher \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --nnodes 2 --node-rank $R --master-addr $HEAD $H \
  --moe-backend marlin --kv-cache-dtype fp8 --block-size 128 --max-model-len 65536 --port 8400
# GLM-5.3 (4 nodes):        --pipeline-parallel-size 4 --nnodes 4   (tokenizer_mode auto -> glm5_next)
# Kimi-K3.1-Pro (8 nodes):  --pipeline-parallel-size 8 --nnodes 8   (MXFP4 on Hopper: untested upstream)
```

The recipe flags for MiniMax (Marlin NVFP4, FP8 KV, block size 128) come from teacher_traces.md. The reasoning
and tool parser names are not set here; take them from each model's vLLM recipe when the traces are generated.

**Open:**
- the first full load of each model;
- the multi-node MP launch on MN5 (InfiniBand, `NCCL_SOCKET_IFNAME`);
- the Kimi MXFP4 path on H100.

## Inkling 2 Small (the 0.35 teacher env, 2026-12-18)

Inkling 2 Small needs no runtime of its own: upstream vLLM **0.35.0** (released 12-08) already has
`Inkling2ForConditionalGeneration`, the sm90 (Hopper) expert / attention kernels, the `inkling` renderer and parsers and
DSpark, so it runs from this env (`wheels_vllm035`, `setup_vllm_teacher.sh`, `$TEACHER_PY`;
`pool_teacher.py --engine teacher`). Serve flags in `teachers.yaml` `inkling2small.serve` (TP8 over 2 MN5 nodes, 7-token
DSpark in `args`). Smoke + bench pool configs: `teacher_smoke_inkling2small_mn5.yaml`,
`teacher_bench_inkling2small_mn5.yaml`. Details: [`teacher_inkling2small.md`](teacher_inkling2small.md).

## Mistral 5 Flash Preview (third runtime, 2026-12-18; NOT USED: licence)

Mistral's vLLM fork has its own env: `source scripts/korbi/vllm/setup_vllm_mistral.sh` → `$MISTRAL_PY`, from
`$OELLM_HYBRID_ENV/wheels_mistral` (209 wheels: the `wheels_vllm035` set hard-linked + the precompiled fork wheel
and 6 newer deps; `scripts/korbi/vllm/fetch_mistral_wheels.sh`). `pool_teacher.py --engine mistral --spec mtp3`;
serve flags in `teachers.yaml` `mistral5flash.serve` (TP8 over 2 MN5 nodes). Smoke + bench pool configs:
`teacher_smoke_mistral5flash_mn5.yaml`, `teacher_bench_mistral5flash_mn5.yaml`. Details:
[`teacher_mistral5flash.md`](teacher_mistral5flash.md).
