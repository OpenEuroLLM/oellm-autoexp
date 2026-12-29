# Jupiter post-training plan: tests, data generation, 100B anneal, merging

Date: 2026-12-29. Scope: final data generation, 100B high-quality annealing
(20B at 64k, 20B at 256k, 60B at 1M), and model merging on JUPITER.

## 1. Access and current resources

- `ssh jupiter` works from the workstation; login node `jpbl-s01-03`, user
  `poeppel1`, architecture `aarch64` (Grace/GH200), 4 x GH200 96 GB per compute
  node, 288 CPU and 481 GB host RAM per node.
- Account `e-sta-openeurollm` is available on partition `booster`, QOS `normal`.
  Its budget ends soon; use e-sta hosts for scale and keep them parked until the
  scale phase.
- `/e/scratch` has about 74 TB free; `/e/data1` is about 90 % used. The 84B
  checkpoint is being copied from MN5 to `/e/data1/.../hybrid_moe_bsc2`; do not
  disturb that transfer.
- DeepSeek-V4.1-Flash-1214 is present at
  `/e/scratch/e-sta-openeurollm/poeppel1/models/DeepSeek-V4.1-Flash-1214`:
  48 safetensors shards, 510,311,407,895 bytes. Shards 47 and 48 hold the two
  Engram tables (101.5 GB each, about 203 GB total).

## 2. Host-job policy

- The old `oellm32b_b1_relaxed_20261103` pool has accumulated queue age and
  priority. Its pending host jobs are available for this work.
- Use **e-ext** old-pool hosts first for the small test phase and speed tests.
  Flow: promote one e-ext host, wait for `RUNNING`, shrink to 16 nodes, then use
  that allocation for tests.
- Keep the new `jupiter_pool_posttrain` e-sta hosts parked for the scale phase.
- The old-pool monitor remains untouched; do not cancel or requeue old-pool jobs
  without an explicit step in this plan.
- Every job change (promote, resize, cancel, requeue) needs the explicit action
  listed below; no broad cleanup or automatic replacement.
- **Old-pool promotion caveat (observed 2026-12-29):** the old-pool monitor
  re-parked `host379` (job `3249416`) back to `Nice=300000` after a manual
  promote while the old pool had no queued run. The old pool's own admission
  logic expects a run to be queued in that pool before it keeps a successor
  promoted. Use the old pool's own run queue (or an explicitly agreed monitor
  adjustment) for the first e-ext test allocation; do not assume a bare
  `scontrol update Nice=0` persists while its monitor is active.

## 3. Sandbox check for agentic traces

Confirmed on the JUPITER login node (`jpbl-s01-03`, aarch64, kernel 5.14.0,
Landlock ABI 6, host Python 3.12.11):

- `python -m oellm_autoexp.rl.sandbox --probe` selects the `rlimit` backend with
  isolation `[fs, net, signal, syscalls]`.
- Landlock ABI 6 and seccomp are active.
- FS, network, `/proc`, signal-scope and syscall probes pass with the same
  results as MN5.
- `bwrap` and `unshare` fail on JUPITER (no `user.max_user_namespaces`); they are
  not usable. `apptainer` is installed, but the container-local RDMA issue
  remains relevant for network-heavy services.
- The JUPITER sandbox tests were run earlier on the login node: 27 passed,
  3 skipped (x86-only header paths, apptainer live).

Still open before agentic trace generation:

- Run `python -m oellm_autoexp.rl.sandbox --probe` and the `tests/unit/rl`
  sandbox tests **inside a JUPITER compute-node training image**, not only on
  the login host.
- Run the sandbox service smoke (`sandbox_service serve`, token auth, bash /
  python / fs / verify / kill checks) on a JUPITER compute node.
- Check that teacher-generated agentic tasks (`sess_*`, `tool_*`, browser/MCP)
  use the available backend; do not rely on `bwrap`/`unshare` on JUPITER.
- Add this as the first test on the 16-node e-ext allocation.
- Current honest status: **sandbox confirmed on the login node only; not yet
  confirmed on a JUPITER compute node or with the teacher/trace pipeline.**

## 4. DSv4.1 one-node feasibility

Model and memory arithmetic:

- Non-Engram weights: about 307 GB (~286 GiB).
- One GH200 node: 4 x 96 GB = 384 GiB HBM.
- Engram tables: about 203 GB, CPU-offloaded to 481 GB host RAM.
- Headroom on one node: roughly 98 GiB before activations, KV and CUDA graphs.
  This is tight but plausible; `teachers.yaml` notes 1 node as tight and 2 as
  comfortable.

Test first on one node (4 GPUs): Engram CPU offload, FP8 KV cache, conservative
`max_model_len` / `max_num_batched_tokens`, and a TP4 x EP or DP4 x EP layout.
Measure load time, HBM, host RAM and tok/s. If one node is too tight, fall back
to 2-node teacher servers. If one node works, a 16-node e-ext host provides 16
one-node servers.

## 5. Run plan

### 5.1 Test phase (e-ext, 16-node allocation)

1. Promote one old e-ext host; wait until `RUNNING`; shrink to 16 nodes.
2. Run a one-node DSv4.1 smoke (4 GPUs): load, memory, tokenizer, chat template,
   reasoning/tool parsing, short generation.
3. Run one-node vs two-node speed tests: concurrency sweep, DSpark on/off,
   prefill/decode throughput and memory headroom.
4. Run sandbox and sandbox-service smoke on the compute node; check filesystem,
   network, signals, seccomp and tool verification.
5. Run a small generation batch through the unified plan, including typo noise
   and deterministic `NoiseVerifyStep`.
6. Run a small fleet test across the 16-node allocation: sharding, resume, merge
   and export.
7. Do not start the scale phase until the test results are reviewed.

### 5.2 Scale phase (e-sta, 100B)

After test sign-off and non-Slurm preparation:

1. Use the parked e-sta host jobs for the scale runs.
2. Decide the per-host packing:
   - data-generation fleet,
   - annealing, or
   - sequential use of one host.
3. Run the 100B stages:
   - 64k: 20B tokens;
   - 256k: 20B tokens;
   - 1M: 60B tokens.
4. Keep CP layouts and the 1M CP memory/speed benchmark in the test phase before
   committing the production config.
5. Save merge inputs and online averages at the planned steps.
6. Evaluate merged and unmerged candidates on the fixed validation and
   capability suites.

## 6. Non-Slurm preparation checklist

- Add the `final100b` ledger scenario: 20B at 64k, 20B at 256k, 60B at 1M.
- Compute per-block needs, existing tokens, generation gaps and epoch caps.
- Confirm the CH/SFT share and whether SFT stays masked inside the anneal.
- Build the missing item pools: `nothink_doc`, `if_doc`, `mtif_doc`,
  `bridge_doc`, `rc_single`, `rc_multi`, `rc_table`, `longdoc_w2`,
  `longbundle`.
- Transfer or rebuild `_items_cool2t` on JUPITER.
- Build the quality-filtered long-document corpus with sampled-section QA and
  full-document answer verification; prepare 64k/256k/1M views.
- Build and verify a JUPITER arm64 host venv for the local vLLM fork.
- Prepare JUPITER annealing configs for 64k, 256k and 1M, including CP,
  packing plans, loss-mask sidecars, online averaging and merge inputs.
- Fix JUPITER paths from the obsolete `/e/fscratch` location to the active
  `/e/scratch` and `/e/data1` locations; verify the transferred 84B checkpoint.
- Prepare the merge/evaluation runbook, HF export checks and stop-token checks.
- Update this document and `sandbox.md` with measured results before scaling.

## 7. Open decisions / gates

- Exact test batch and task set for the first 16-node e-ext allocation.
- Whether to attach the old e-ext allocation to the new posttrain pool or use
  direct `srun --overlap` steps.
- Whether one-node DSv4.1 serving is fast enough for data generation or two
  nodes are required.
- The 100B stage node counts and whether data generation and annealing share an
  e-sta host.
- Final CH/SFT mix and decay/merge schedule.
