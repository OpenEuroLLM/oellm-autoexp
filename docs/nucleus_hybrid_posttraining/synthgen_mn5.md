# Mass synthetic-data generation on the main run's buffer nodes (MN5)

Written 2026-12-16. Status: **prepared, not enqueued.** The generators are in [`synthetic_data.md`](synthetic_data.md)
and [`tool_traces.md`](tool_traces.md). Teacher serving and its measured speed are in
[`teacher_speed_mn5.md`](teacher_speed_mn5.md).

## 1. How a generation run coexists with the main run

The main run is a 256-node pool run (priority 150 or more) on a 263/264-node host of `mn5_pool_e264`. The
remaining 7-8 nodes are its spares. What the pool does, read from `oellm_autoexp/monitor/pool.py` (assign pass,
step 4) and `scripts/pool/supervisor.sh` (`run_free_nodes`, `excluded_ok_nodes`):

| question | answer from the code |
|---|---|
| Does a higher-priority queued run preempt a running lower-priority one? | **No.** Priority only orders the queue: each tick assigns queued runs in priority order to whatever is free. Nothing is ever preempted for a queued run. |
| So can a low-priority run make a main-run restart wait? | **Yes**, if it holds nodes the restart needs. Example: one main node fails and is excluded, so 262 nodes are usable. A 2-node generation run on healthy spares then leaves 254 free, fewer than 256, and the main run waits until the generation run ends. This happened to an eval on 11-11 and 12-07; see the memory notes on main-run spare nodes. |
| Where does a `pool_use_excluded_nodes` run go? | To the pool's and host's **excluded** nodes first. The main run can never use those. If too few excluded nodes are free, the run **spills onto healthy nodes**. |

**Conclusion:** the pool's own rules cannot guarantee that the main run never waits. Priority 5 orders the
queue correctly, but nothing removes a running low-priority run. The guarantee therefore comes from the run
itself, in `scripts/posttrain/traces/synthgen_run.py`. None of this changes pool or host settings:

1. **Placement guard.** At start, every node of the step must be on the pool's exclusion list, the host's
   exclusion list, or its `dead_nodes`. If any node is not, the run exits at once (rc 0) and starts nothing. A
   generation run therefore never sits on a node the main run could use.
2. **Yield.** Rank 0 checks every 60 s and ends the segment gracefully on any of:
   - a run of priority ≥ 100 that has been queued without an assignment for more than 120 s (a main run that
     is waiting for nodes);
   - this run's own `stop` or `preempt` marker;
   - a host `control/{exit,signal,freeze}` marker (handover or resize).

   SIGTERM, SIGINT and SIGUSR1/2 end the segment the same way.
3. **Clean exit** on every rank:
   - the engine processes are terminated;
   - our own `/dev/shm` files from this segment are removed (on 12-07 a leftover `/dev/shm` broke the main
     run's NCCL init);
   - a `done` marker is written so the headless rank stops too.
4. `pool_priority: 5` and `state_events: []`: the pool never retries the run by itself.

**What is left over:** a main run that becomes able to use a node only after an operator re-admits an excluded
node. The yield covers that case: the main run's queue entry waits more than 120 s, and the generation run
stops within about 1-3 min.

- MN5-side checks (12-16, `autoexp_synthgen`, read-only): `--dry-run` of A/B/C resolves all 15 tasks (0 done). The guard read host003's excluded set (after the comment fix 0f94ff6d) and **would yield right now** because of `e264.0367 teacher_bench_kimik31pro` (priority 500, 8 nodes, queued about 42 h; it can never fit beside the 256-node main run).

**Capacity:** on 12-16 host003 has 6 excluded nodes in its allocation: as07r1b14 and as07r5b14 (host list),
plus as07r5b03, b09, b11 and b20 (pool list). That is room for 3 two-node servers.
- host003 ends around 12-16 16:24. Its successor host004 has its own exclusion lists, so the capacity must be
  recounted there.
- With fewer than 2 excluded nodes free, a run lands on healthy nodes and exits at once (rc 0, nothing lost).

## 2. Files

| file | role |
|---|---|
| `scripts/posttrain/traces/synthgen_run.py` | the driver. Serves via `pool_teacher.py` (DP8 × EP, DSpark 5, memory budget `--gpu-memory-utilization 0.96 --max-num-batched-tokens 2048 --max-num-seqs 128`, Engram across DP), runs the clients of one plan part on the head node, and writes the segment summary plus `_provenance.jsonl` per block. `--dry-run` prints the client commands. |
| `config/posttrain/traces/synthgen_tranche1.yaml` | the tranche-1 plan: 3 parts, 15 tasks, a total target per task (attempted items), concurrency weights (384 in flight per server) |
| `config/experiments/korbi/posttrain/synthgen_mn5.yaml` | the pool run: 2 nodes, 5:30 h, priority 5, excluded nodes, snapshot `autoexp_synthgen` |
| `scripts/posttrain/traces/synthgen_items_mn5.sh` | the items not in `items_v0`: `tool` (fc mock 20k, env 12k and pi 12k sessions; MN5 login) and `longctx` (3,000 FinePDFs docs of 8-56k tokens, fetched on the workstation and streamed to MN5) |
| `tests/unit/traces/test_synthgen_run.py` | guard, yield, plan → argv, resume count (4 tests, CPU) |

## 3. Tranche 1 (target ~0.5B kept tokens; estimates from the small runs)

| part | task | items | target (attempted) | est. kept tokens |
|---|---|---|---:|---:|
| A | nothink (general + IF + multilingual) | items_v0/nothink (54.5k) | 54,500 | ~30M |
| A | bridge (think English, answer in X) | items_v0/bridge (28k) | 28,000 | ~55M |
| A | mtif | items_v0/mtif (8.8k) | 8,700 | ~20M |
| A | identity (8 languages per row, placeholders kept) | items_v0/identity (274) | 274 | ~1M |
| A | levels **medium + high only** (+ verified `/no_think` row = answer-only version of the reasoning prompt) | items_v0/levels (math) | 6,000 | ~30M |
| B | tool env / pi / fc mock (no designed scenarios) | _items/sessions_env, sessions_pi, fc_items | 12k / 12k / 20k | ~80M / ~47M / ~26M |
| C | safety (Aegis + 6,000 edgy over-refusal prompts) | items_v0/safety (20.8k) | 20,700 | ~25M |
| C | chat (persona × task, user simulator) | — | 25,000 | ~75M |
| C | longctx (real documents ≤ 56k tokens) | _items/longctx_docs | 3,000 | ~100M (~6M loss) |
| C | problems math / if / code / tool (RL pool + chat rows) | items_v0/levels for math | 3k / 2k / 2k / 1k | ~20M |

Outputs go to `/gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/<task>/<gen>.jsonl`, one record per
attempted item, kept or dropped. Each block gets a `_provenance.jsonl` (snapshot `SYNC_STAMP`, weights, nodes,
job, counts before and after). Segment summaries go to `_runs/segments/part<X>.jsonl` and client logs to
`_runs/logs/`.

Expected cost per server, from the DSpark measurement of teacher_speed_mn5.md (6.3k tok/s at C=192): about
23M generated tokens per hour. The tranche is about 400-500M generated tokens, i.e. about 20 server-hours, or
about 160 GPU-h plus about 20 min of load per segment.

## 4. Run it (once the go is given)

```bash
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_synthgen
cd $S && bash scripts/posttrain/traces/synthgen_items_mn5.sh tool                      # once (MN5 login)
TMP_DIR=... bash scripts/posttrain/traces/synthgen_items_mn5.sh longctx                # once (workstation)
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
  -C $S/config --config-name experiments/korbi/posttrain/synthgen_mn5 aux.part=A --yes  # B, C likewise
```

Re-enqueue a part to continue it. After the tranche:
1. `synth_data.py stats` / `export` per block (and `tool_traces.py stats` / `export` for B);
2. `build_chat_mask_data.py --out-dir /gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft_v1/<block>/synth_ds41_t1`
   (mode flags and levels from the row meta);
3. `chat_shard_check.py` on the new shards.

## 5. Checks done (2026-12-16)

- 4 unit tests pass locally, plus the 17 `-k tool` traces tests after the tool_domains fix (`tests/unit/traces/test_synthgen_run.py`).
- `--dry-run` of all three parts prints the expected client commands.
- `run_autoexp --dry-run-root` renders the job: 2 nodes, `--ntasks-per-node=1`, `--gres=gpu:4`, 5:30 h, the
  driver from `autoexp_synthgen`.
- **Not tested:** the driver against a live server and a real pool step (no GPUs used; the weights-dependent
  smoke is the first enqueue).
- Item files in `synth/_items/` (12-16):
  - `fc_items.jsonl`: 20,000 items. The fc-pool needed the bank owner fix 96f04615.
  - `sessions_env.jsonl`: 12,000 sessions.
  - `sessions_pi.jsonl`: **missing**. 12k sessions take more than 280 s of CPU and the login node kills them;
    build it in a job or with a smaller `--n`.
  - `longctx_docs.jsonl`: only **93 docs** from 80 FinePDFs files (about 1.2 per file pass the 8-56k token /
    edu >= 2 filter), so 3,000 docs need about 2,500 files.
  - These item files are now built by another track (snapshot `rlmt`), as a typed config.

## 6. Open points

- **Other runs at priority 500:** `teacher_bench_*` and `synth_gen_*` (the teacher-speed track) are enqueued
  with `pool_priority: 500` and excluded-node use.
  - A queued one is placed before a main-run restart (150) in the same tick, and can spill onto healthy
    nodes. **This is a risk to the main run.**
  - A queued run at priority ≥ 100 also keeps synthgen from starting: it yields.
  - On 12-16 `e264.0367 teacher_bench_kimik31pro` is PENDING on host003.
- The `levels` low level, DeepSeek's reasoning style, and the CH shares are still the user's decisions
  (synthetic_data.md §10).
- `synth_v0.yaml`'s `ds41flash` entry still names the 1017 revision; the served weights are 1214
  (teachers.yaml). The provenance records the served weights.
