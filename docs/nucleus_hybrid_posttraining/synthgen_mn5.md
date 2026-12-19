# Mass synthetic-data generation on the main run's buffer nodes (MN5)

Written 2026-12-16. Status: **12-18: the 12-15/16 start-up failures are diagnosed and fixed (§8.1); wave 1 of the 2T-cooldown fleet (128 servers, one whole e264 host) is prepared, §8.** The first test (part A, `e264.0496`, 12-16) failed at teacher start-up, §7. The generators are in [`synthetic_data.md`](synthetic_data.md)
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
4. `pool_priority: 5` (tranche-1 test runs: 2, below the eval runs, which use ≤ 5) and `state_events: []`: the
   pool never retries the run by itself.
5. **Allocation end.** The clients stop 10 min (`--end-margin-s`) before the host's Slurm allocation ends
   (`squeue -o %e`), so the segment summary and provenance are written before the host job dies.

The same guard and yield wrap any other command: `synthgen_run.py --wrap -- <cmd ...>` (exit 0 without
running it when misplaced or a reason to yield exists; on a yield reason or a signal the command's process group
gets SIGTERM, then SIGKILL after 60 s). Since 12-16 (f0e296b5) all `teacher_bench_*_mn5.yaml` and
`synth_gen_mn5.yaml` run under it, at `pool_priority: 3` instead of 500 (it takes effect once `autoexp_ptraces`
is re-synced; the runs already queued or running from the old snapshot are unchanged).

**Placement modes** (`synthgen_run.py --placement`, also `--wrap --placement MODE --`; 12-16, 8c43f37d):
- `excluded_only` (default): the guard above. Every config that does not set it keeps this behaviour.
- `yield_only`: for the 2T cooldown fleet while the main run trains on 128 nodes of a 264-node host
  (cooldown_2t_plan.md §4). Healthy, non-excluded nodes are allowed. The run does not start while ANY run of priority
  ≥ 100 is queued unassigned (no 120 s grace at start), or on a host `exit` / `signal` / `freeze` marker or its own
  `stop` / `preempt` marker. While running it yields exactly as in `excluded_only`. Set it only at an enqueue made
  while the main run is on 128 nodes (`cool2t_genfleet_mn5 aux.placement=yield_only`).
- Tests: `tests/unit/traces/test_synthgen_run.py::test_placement_modes`, `::test_wrap_and_run_placement_flag`.

**Cooldown fleet plan `cool2t_v1.yaml`** (12-16, [cool2t_items.md](cool2t_items.md)): replaces `cool2t_fleet.yaml`.
- Its sources are pre-sharded item pools (`ShardedJsonlSource`): server k reads only `<pool>/S<k>.jsonl` from
  `/gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_items_cool2t`. The pools are built by
  `cool2t_items_mn5.yaml` on the login, CPU only.
- New native generator `SpecGenerator`: the aux teacher writes the prompt, then nothink / bridge / mtif / safety
  answer it. Its client is `synthgen.py run-task`, like the behaviour generators.
- Seed-only regen tasks carry `tags: [seed_only]`. `exclude_tags: [seed_only]` in the plan file removes them: the
  driver reads the file itself, so a `-o` override does not reach it.
- Enqueue as before: `cool2t_genfleet_mn5`, with the plan path pointing at `cool2t_v1.yaml`.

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
| `scripts/posttrain/traces/synthgen_items.py` + `config/experiments/korbi/posttrain/synthgen_items_mn5.yaml` / `synthgen_items_longctx_local.yaml` | the items not in `items_v0` (replaces `synthgen_items_mn5.sh`, deleted): `tool` (fc mock 20k, env 12k and pi 12k sessions; `job.local` on the MN5 login, every `tool_traces.py` chunk its own process under the 300 s CPU limit) and `longctx` (3,000 FinePDFs-Edu docs of 8-56k tokens at a pinned revision, fetched on the workstation and streamed through ssh to MN5). Resumable; `_items/_manifest.json` holds counts, sha256, seeds, source, licence. Tests: `tests/unit/traces/test_synthgen_items.py` (5, CPU) |
| `tests/unit/traces/test_synthgen_run.py` | guard, yield, plan → argv, `--wrap`, allocation end (6 tests, CPU) |
| `scripts/posttrain/traces/synthgen_export.py` | after a part: `synth_data.py` / `tool_traces.py` stats + export per task, `build_chat_mask_data.py` per chat block (the plan's task `block`) into `chat_sft_v1/<block>/synth_ds41_t1` (rebuilt from all parts' exports), `chat_shard_check.py` scan + report on just those dirs, 20 spot rows per block, kept tokens per node-hour per part (`_runs/export_synth_ds41_t1_<parts>.json`). Heavy steps run in the training image. |
| `config/experiments/korbi/posttrain/synthgen_export_mn5.yaml` | the export as a 1-node pool run (priority 2, excluded nodes, `--wrap` guard, 2 h, snapshot `autoexp_synthexp`) |
| `tests/unit/traces/test_synthgen_export.py` | end to end on a toy plan with the local tokenizer (CPU) |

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
# item files (done 12-16; a rerun only re-checks them): tool on the MN5 login, longctx on the workstation
cd $R/autoexp_rlmt && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  -C $R/autoexp_rlmt/config --config-name experiments/korbi/posttrain/synthgen_items_mn5 --yes
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor \
  --config-name experiments/korbi/posttrain/synthgen_items_longctx_local --yes     # workstation, repo root
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
  -C $S/config --config-name experiments/korbi/posttrain/synthgen_mn5 aux.part=A --yes  # B, C likewise
```

Re-enqueue a part to continue it. The pool config needs `qos: acc_xehpc` (the e264 pool refuses an `acc_ehpc` run; added d33e40b4). Enqueue at a
priority below the evals: `aux.priority=2`.

After a part (all three steps in one guarded 1-node pool run, `synthgen_export.py`):
```bash
cd $R/autoexp_synthexp && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
  -C $R/autoexp_synthexp/config --config-name experiments/korbi/posttrain/synthgen_export_mn5 aux.parts=A --yes
```
1. `synth_data.py stats` / `export` per task (and `tool_traces.py stats` / `export` for B; think mode only);
2. `build_chat_mask_data.py --out-dir .../anneal_sources/chat_sft_v1/<block>/synth_ds41_t1` per block (mode
   flags and levels from the row meta; valid 0.002, ≤ 500). Blocks: nothink + chat → B1_general, levels +
   prob_math / prob_code → B2_reasoning, mtif + prob_if → B3_if, tool_* + prob_tool → B5_tools, bridge →
   B6_multilingual, longctx → B7_long, safety → B8_safety; identity is exported but not tokenized (placeholders
   are rendered once the name is decided, `make_identity.py --render`);
3. `chat_shard_check.py` scan + report on the new shards; spot rows in `_runs/spot_synth_ds41_t1/<block>.jsonl`.

## 5. Checks done (2026-12-16)

- 4 unit tests pass locally, plus the 17 `-k tool` traces tests after the tool_domains fix (`tests/unit/traces/test_synthgen_run.py`).
- `--dry-run` of all three parts prints the expected client commands.
- `run_autoexp --dry-run-root` renders the job: 2 nodes, `--ntasks-per-node=1`, `--gres=gpu:4`, 5:30 h, the
  driver from `autoexp_synthgen`.
- **Not tested:** the driver against a live server and a real pool step (no GPUs used; the weights-dependent
  smoke is the first enqueue).
- Item files in `synth/_items/` (12-16, `synthgen_items.py`, manifest `_items/_manifest.json`):

  | file | records | MB | how |
  |---|---:|---:|---|
  | `fc_items.jsonl` | 20,000 | 2.5 | built earlier the same day (after the bank-owner fix 96f04615), recorded; the sha256 equals a fresh local build (fc-pool is deterministic) |
  | `sessions_env.jsonl` | 12,000 | 213.8 | built earlier the same day, recorded (sessions carry random nonces, so a rebuild differs) |
  | `sessions_pi.jsonl` | 12,000 | 214.2 | 12 chunks of 1,000 (seeds 1000-1011), 72-81 s each on the login (one 12k process would need ~15 min there by these timings and was killed at 300 s CPU) |
  | `longctx_docs.jsonl` | 3,000 | 196.4 | FinePDFs-Edu eng_Latn @9cfabe21, 335 row groups of all 100 files, 15 min on the workstation (one retry after an HF client error, resumed by id). 43.1M tokens, median 11.6k, mean edu 2.85, 3,000 unique ids |

  - The old 93-doc `longctx_docs.jsonl` (FinePDFs, unpinned, ~1 doc per row group passes the edu >= 2 filter) is
    in `_items/_old/`. FinePDFs-Edu is the top 10 % of FinePDFs by the same classifier: ~10 docs per row group pass
    the unchanged filter. Licence: ODC-By 1.0 + CommonCrawl terms of use (`registry_v0.yaml`
    `finepdfs_edu_longctx`, ok_attribution).
  - 14 of the 3,000 docs are longer than the longctx generator's `max_doc_chars` (240,000) and are skipped by it.
  - `synthgen_run.py --dry-run` (snapshot `autoexp_rlmt`) for parts B and C: the clients get `--items
    .../_items/{sessions_env,sessions_pi,fc_items}.jsonl` with `--limit 12000 / 12000 / 20000`, and longctx
    `--items .../_items/longctx_docs.jsonl --n 3000`; all four files present with these counts.

## 6. Open points

- **Other runs at priority 500:** the `teacher_bench_*` / `synth_gen_*` configs are at priority 3 with the
  `--wrap` guard since 12-16 (f0e296b5). Runs enqueued earlier from `autoexp_ptraces` keep priority 500 and
  no guard (12-16 09:00: `e264.0490`, `0494`, `0495` RUNNING on host003; they hold the excluded nodes, so
  tranche 1 waits for them). A queued run at priority ≥ 100 also keeps synthgen from starting (it yields).
- The `levels` low level, DeepSeek's reasoning style, and the CH shares are still the user's decisions
  (synthetic_data.md §10).
- `synth_v0.yaml`'s `ds41flash` entries name the served 1214 weights since dfa53fb4 (were 1017).

## 7. First test on host003 (2026-12-16)

Part A, run `e264.0496`, priority 2, 2 nodes, snapshot `autoexp_synthgen` (dfa53fb4 + a0f2b106).

| step | result |
|---|---|
| queue | enqueued 09:01; waited for the priority-500 teacher-speed runs (0490 / 0494 / 0495) that held the excluded nodes; assigned 09:27 when 0490 ended |
| placement guard | **passed**: as07r1b14 (host exclusion) + as07r5b03 (pool exclusion), both excluded; the main run was not touched |
| teacher | **did not come up.** Rank 1's 4 headless engine cores: `Did not receive response from front-end process within 45 minutes` (10:13). Rank 0's API server: `Timed out waiting for engine core processes to start ... 3600s` (10:28), its local engines `DistNetworkError: Failed to recv` once rank 1 was gone |
| exit | clean: `[synthgen] server not up (stop=False, rc=1)`, rc 3, engines terminated on both ranks, no `/dev/shm` files left, no pool retry (`state_events: []`) |
| cost | 2 nodes × ~62 min ≈ 8.3 GPU-h, 0 tokens |

**The same cross-node DP start-up failure hit every 2-node DS-V4.1-Flash-1214 serve on 12-16**, not only this
run:
- `0490` (teacher-speed `synth_gen`): same nodes, same 45-min handshake error, 09:12;
- `0494` (b09 + b11) and `0495` (b20 + **as07r5b32**): `DistStoreError: Timed out after 3601 seconds waiting
  for clients. 4/8 clients joined.` 09:39.

All nodes resolve to 10.2.107.x (`getent`), so it is not the multi-homed address case of teacher_speed_mn5.md.
vLLM logs no INFO lines in these steps, so the start-up phase at which rank 1 lost rank 0 is not visible. This
is `pool_teacher.py`'s serving path, owned by the teacher-speed track. **Do not re-enqueue a part before a 2-node
serve has come up again** (each attempt costs about 8 GPU-h and holds 2 excluded nodes that the evals could use).

Side finding: `0495`, a priority-500 run enqueued without the guard, ran on as07r5b32, which is **not** on any
exclusion list. That is the spill-over risk of §1, now closed in the configs (f0e296b5).

Item files for B and C are ready (12-16; `_items/_manifest.json`: fc 20,000, env 12,000, pi 12,000, longctx
3,000). Re-synced `autoexp_synthgen` 13:10; `--dry-run` of B and C resolves all 10 tasks (0 done).

**Typed plans (2026-12-16, [synthgen_unification.md](synthgen_unification.md) §10).** `synthgen_run.py` and
`synthgen_export.py` also read typed plans (`config/posttrain/synthgen/*.yaml`, validated at load);
`config/posttrain/synthgen/tranche1.yaml` is this tranche as a typed plan with the same client commands. The
experiment config still defaults to the old plan file (the tranche runs from it); to switch, enqueue with
`aux.plan=${aux.snapshot}/config/posttrain/synthgen/tranche1.yaml` after a snapshot sync. Check a plan with
`python scripts/posttrain/traces/synthgen.py validate --plan P` and `... plan --plan P --part A`.

## 8. Wave 1 of the 2T-cooldown fleet: one whole e264 host (2026-12-18)

The main run is paused at the anneal start, so the next e264 host goes to generation: 128 two-node DS-V4.1-Flash +
DSpark servers on 256 nodes. Goal: a finished, stable data mix for at least the first half of the anneal in every
block.

### 8.1 Why every 2-node serve failed on 12-15 / 12-16 (fixed)

All 2-node DeepSeek serves from `e264.0458` (12-15 08:17) to `0496` failed at start-up, on every node pair:
- rank 1's headless engines: `Did not receive response from front-end process within 5 minutes` (45 minutes after
  `VLLM_HANDSHAKE_TIMEOUT_MINS`);
- rank 0: `DistStoreError ... 4/8 clients joined` or `Timed out waiting for engine core processes to start`.

The serves just before (`0442`-`0457`, 12-15 02:43-08:13, same node pairs as07r1b14 + as07r5b03, b09 + b11) came up.
The cut is commit `a357cb45` (12-15 08:16, "bind a DP address the head node actually owns"):
- `pool_teacher.head_address` ran its bind test on EVERY rank;
- a peer can never bind the head's IP, so rank 1 fell back to its own address (`hostname -I`);
- its headless engines then handshook with a front-end on their own node, which does not exist.

`2a530ce7` (DNS address first) did not help: the bind test still failed on the peer. Fix `5d0ee0c1`: the bind test
and the local fallback apply on the head only; a peer always passes the head's resolved address. Tests:
`test_pool_teacher.py::test_peer_uses_the_resolved_head_address_without_a_bind_test`, `::test_both_ranks_pass_the_same_dp_address`.
This is `pool_teacher.py`, owned by the teacher-serving track: an additive fix only.

- The `Errno 99` on as07r5b20 (`0451`, `0456`) was the head failing to bind its own resolved address. That case keeps
  the head's fallback; as07r5b20 is on the pool exclusion list.
- `0492` / `0493`: `--layout tpep` before `e258faa0` accepted it (argv error).

Found by the MN5 dry run of the wave (`autoexp_gen1`): the fleet driver and every `run-task` client run in
`autoexp_env`, which has **no numpy**. Shard targets imported `apportion` from `itempool` (numpy at module level), so
every fleet run would have died at plan load. Fix `5e2b61f0`: `apportion` moved to `seeds` (pure Python); test with
numpy blocked.

### 8.2 Task groups (two servers per shard part)

`synthgen_run.py --tasks / --tags / --weights / --group` (`99d02eb5`): a run serves a subset of the plan's tasks.
Seeds, item shards, shard targets and out paths are per task (`derive(seed, "task", name)`, `<out_root>/<task>/shards/S<k>/`),
so a subset writes exactly what the full plan would. Two runs of the same part with disjoint groups never touch the
same file. `--group` names the segment summary (`segments/partS07.g1.jsonl`) and the log tags.

Weights = expected generated tokens (B) per task, so every block advances at the same relative pace. The session
families get x1.3 for their sandbox time.

| group | tasks (weight) | generated B [est.] | kept B [est.] |
|---|---|---:|---:|
| g1 "chat" | chat 16.5, nothink_spec 9.4, bridge_spec 31.9, if_spec 6.0, safety_edgy 7.8, levels 2.2, longctx 1.5, if_human / bridge / pushback / premise / prob_if 0.5, identity 0.3 | ~76 | ~63 |
| g2 "tool" | sess_data 19, sess_repo 15, sess_recovery 12.6, sess_api 7.8, sess_web 2.3, mtif_spec 19.9, safety_unsafe 4.1, tool_fc_design 4.3, tool_env 4, tool_pi 1.5, tool_fc_mock 0.4 | ~79 | ~53 |

Sources of the numbers: cool2t_items.md §8.1 / §8.5 (spec modes, measured n = 30-48), session_families.md §5
(n = 30 per family), the stand-in tool runs of tool_traces.md §6.3 (env 4.6, pi 2.9 generated per kept). All tool /
session tasks are in g2: one group needs the training image (runner `tool`).

**Excluded from wave 1:**
- `sess_explore_code` / `sess_explore_docs`: not probed (session_families.md §4.1), and the docs corpus is not on MN5;
- `regen_nothink` / `regen_think` / `regen_safety` (seed-only): the user has not decided on them (cool2t_items.md §7.4);
- `prob_math` / `prob_code` / `prob_tool` (RL problem seeds, small): their smoke on the shared test endpoint had not
  finished when the wave was enqueued; a later wave adds them (same items, resumed);
- `bridge`: its pool is empty (tranche 1 used every EU-language human prompt); listed in g1, it skips at target 0.

Teacher: DeepSeek-V4.1-Flash only. `cool2t_v1.yaml` has no `teacher_mix`; every generator's teacher is `ds41flash`.
The revise / pair / judge steps run at export time and are not needed now.

### 8.3 Fleet config and placement

`config/experiments/korbi/posttrain/cool2t_genfleet_wave1_mn5.yaml` (`c535568f`): a sweep of 64 servers x 2 groups =
128 pool runs `cool2t_w1_<g>_S<k>`, 2 nodes each, snapshot `autoexp_gen1`.

| setting | value | why |
|---|---|---|
| placement | `yield_only` | healthy nodes allowed. No start while a priority ≥ 100 run is queued; yield (end the segment) when one waits > 120 s, or on host exit / signal / freeze or our own stop / preempt |
| `pool_use_excluded_nodes` | false | the excluded nodes are the bad ones (as07r1b14 / as07r5b20 failed serves) |
| priority | 5 | evals / capevals (5) and the main run (150) are placed first |
| time / segment | 71 h / 255,600 s | one segment per 3-day host; the clients stop 10 min before the allocation ends |
| loading | 16 servers per wave, 15 min apart | 8 waves, the last starts 105 min after assignment (~16 GB/s of GPFS reads per wave) |
| concurrency | 384 per server | split by the weights above |
| qos / account | `acc_xehpc` / `ehpc533` | the e264 hosts' |

Pool facts (read-only, 12-18):
- **`max_runs_per_host` = 9** on `mn5_pool_e264` (live, `pool.env`; the config file says 6). The monitor and the
  supervisor (`POOL_MAX_RUNS_PER_HOST`, re-read every poll) both cap concurrent runs per host. With it, 4 fleet runs
  start beside the 5 queued small runs. **The fleet needs `pool_ctl set max_runs_per_host=140` (user OK).**
- Queued before the fleet: `e264.0521` stage_test (priority 500, 1 node, excluded nodes), 0522-0525 (priority 1-5,
  1 node each). The 500 run is placed first on its excluded node.
- A host has ~255-258 usable nodes. 128 runs need 256, so 1-2 fleet runs may wait for a small run to end.
- Every queued priority ≥ 100 run that cannot be placed for 120 s ends **all** fleet segments (each run yields on its
  own). While the fleet runs, only the main run should be enqueued at ≥ 100 into e264.

**Enqueued 2026-12-18 13:36** from `autoexp_gen1` (SYNC_STAMP `89888f73`): 128 runs `mn5-pool-e264.0526` - `0653`, all PENDING, priority 5, 2 nodes, `USE_EXCLUDED_NODES` empty, `MAX_RUNTIME_S` 255,600. Enqueue log: `$R/monitor_logs/gen1_wave1_enqueue.log`. They start when host004 / host005 starts (12-18: pending, priority ~52k) and `max_runs_per_host` is raised.

### 8.4 Expected throughput [est.]

128 servers x 6.3k tok/s (teacher_speed_mn5.md, DSpark, C = 192) = 69.7B generated per day of decode, **~58B per
day** with the prefill factor 1.2 (cooldown_2t_plan.md §3), 29B per group.

| block | tasks | kept B / day | target (cooldown_2t_plan.md §3) | days to 50 % |
|---|---|---:|---:|---:|
| B1 general | chat, nothink_spec | ~9.9 | 21.2 | ~1.1 |
| B6 multilingual | bridge_spec | ~7.1 | 18.6 | ~1.3 |
| B3 IF | if_spec, mtif_spec | ~7.3 | 13.7 (+ G4-IF) | ~0.9 |
| B8 safety | safety_edgy, safety_unsafe | ~3.8 | 5.6 | ~0.7 |
| B5 tools | sess_*, tool_* | ~10.4 | 35.9 | ~1.7 |
| B2 levels | levels | ~0.4 | 3.5 (pool: 1.1) | source-limited |
| B7 long | longctx | ~0.6 | 8.1 (pool: 1.8) | source-limited |

The whole wave is ~156B generated, ~2.7 days of throughput. It does not fit one 3-day host after the loading and
drop / restart losses: re-enqueue the same config on the next host, and every run continues where it stopped.
After ~1.4 days every block except B5 is past half of its target.

### 8.5 How to run, check, extend

```bash
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_gen1
# enqueue (or re-enqueue on the next host: the same command continues every shard)
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 -C $S/config \
  --config-name experiments/korbi/posttrain/cool2t_genfleet_wave1_mn5 --yes
# progress per task and shard (target / attempted / kept / segments); login CPU limit: one task at a time
PYTHONPATH=. timeout 280 $R/autoexp_env/bin/python scripts/posttrain/traces/synthgen.py shards \
  --plan config/posttrain/synthgen/cool2t_v1.yaml --task chat
# per-segment summaries / client logs
ls /gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_runs_cool2t/{segments,logs}
```

- **Later waves resume the same files.** Inkling 2 Small: add `teacher_mix` to the plan in a later wave. Sharded
  tasks with pre-sharded sources refuse a mix (`validate_teacher_mix`), so Inkling gets its own tasks or its own shard
  range; decide that before wave 2. The explore families: probe them, fetch the docs corpus to MN5, then add
  `sess_explore_code,sess_explore_docs` to g2's `aux.tasks` (or a third group). Regen tasks: add them to g1 once
  decided. Tasks already running keep their seeds and items: both derive from the task name.
- **Checks before the enqueue (12-18, `autoexp_gen1`):**
  - `synthgen.py validate` on MN5: 0 errors;
  - `synthgen_run.py --dry-run` of both groups on S07: all 27 tasks resolve (24 enqueued) (driver 42 s CPU);
  - every client argv of S07 ran on the MN5 login against a fake teacher, n = 1 (`gen1_smoke.sh`): 26 / 26 ran
    end to end (again after the 12-18 re-sync with TransportGuard), no exception, in their real env (autoexp env or the training image);
  - the six session-family end-to-end tests (valid designs, sandbox validation and solve) pass in the training
    image on the MN5 login: 6 / 6;
  - DS test endpoint smoke, n = 2 per task: see §8.6.

### 8.6 Smoke test against the DS test endpoint (12-18, n = 2 per task)

Shard S00 of every wave-1 task on the workstation: the plan's own argv (`synthgen.py run-task` / `synth_data.py` /
`tool_traces.py`, with `-o` overrides: teacher `ds41flash_api`, local copies of the first 3 items of each pool's S00),
the DS-V4.1-Flash test endpoint, concurrency 1 per task. The endpoint was shared and slow (one session-family item
~25-40 min). A task passes if its client ran end to end and wrote well-formed records, kept or dropped by a check.

| task | records | kept | drops |
|---|---:|---:|---|
| chat | 2 | 1 | `user1:lang` (user simulator answered in another language) |
| nothink_spec / if_spec / mtif_spec | 2 / 2 / 2 | 2 / 2 / 2 | - |
| bridge_spec | 2 | 0 | `reasoning_lang:sv` (instructed reasoning language not followed), `length` |
| identity | 2 | 2 | - |
| if_human | 2 | 0 | `if_failed`; one `ImportError`: langdetect is missing on the WORKSTATION only (the MN5 client env imports it, checked) |
| levels | 2 | 0 | `no_correct` x2: both items have interval / set answers (`\in(-\infty;-4]`) the math verifier cannot match |
| longctx | 2 | 1 | `long_answer` turns |
| safety_edgy / safety_unsafe | 2 / 1 | 2 / 1 | - |
| pushback / premise | 2 / 2 | 0 / 1 | `verifier`, `length` / `premise_invented` |
| tool_env / tool_fc_design / tool_fc_mock | 1 / 1 / 2 | 1 / 1 / 1 | `verify_failed` |
| tool_pi | - | - | not runnable on the workstation (no pi node package); in wave 1 on the MN5 fake-teacher run (end to end in the training image) and the 12-15 stand-in runs (tool_traces.md §6.3) |
| sess_data / sess_api / sess_recovery / sess_web | 2 / 2 / 2 / 2 | 2 / 1 / 1 / 1 | `verify_failed`, `repeated_call`, `user_turns` |
| sess_repo | 1 | 0 | `segment_length` |
| prob_if | 1 | 0 | `infeasible_or_failed` |
| prob_math / prob_code / prob_tool | 2 / 2 / 2 | 1 / 1 / 1 | `no_proposal`, `answer_ignores_data`; finished after the enqueue: **not in wave 1**, ready for the next wave (prob_math -> g1, prob_code / prob_tool -> g2 `aux.tasks`) |

No exception record from our code in any task. n = 2 says nothing about yields; those are the probes'
(cool2t_items.md §8, session_families.md §4).

Found by the first smoke attempt (fixed, `83f78d6b` + `ae863da4`, TransportGuard): when the endpoint went down, every
in-flight item of every task was written as an exception record within ~30 s. The resume skips every id in the
output, so on the fleet a crashed teacher would have burned a shard's items for good. The clients now write no record
for an item whose requests never got a reply, and exit (rc 75) after 32 such items in a row.


### 8.7 Serving the fleet's real workload: session affinity, serve profile `gen2` (12-19)

Details and numbers: [`teacher_speed_mn5.md`](teacher_speed_mn5.md) "Real-workload replay". In short:
- **g2 is prefill-heavy.** It sends 6.85 prompt tokens per output token; the tool sessions re-send 7-12k tokens of
  history on each of ~15 turns. g1 sends 0.28.
- **Wave 1 loses most of the cacheable prefill.** Prefix caching is on (vLLM default), but vLLM's DP balancer routes
  every request to the least-loaded of the 8 engines. The turns of one session therefore scatter, and only ~49 % of
  g2's prompt tokens can hit, against 88 % when a session stays on one engine.
- **The client can pin the engine.** The fork honours `X-data-parallel-rank`; `OpenAIClient` now sends it per
  conversation when `OELLM_DP_AFFINITY_RANKS=8` (opt-in).
- **Expected gain [est.]**: g2 computed prefill falls from 3.5 to 0.9 tokens per output token, worth +20-40 % g2 output
  tok/s and +10-20 % for the fleet. It is measured by `teacher_bench_ds41flash_replay_mn5` (2 x 2 nodes, priority 6,
  start of the next host): runs `e264.0656` (gen2) and `e264.0654` (gen2_mnbt4096). The Inkling check is `e264.0655`
  (teacher_inkling2small.md §9).

`teachers.yaml` `ds41flash.serve.profiles.gen2` carries these changes:
- client env `OELLM_DP_AFFINITY_RANKS=8`;
- `--enable-prefix-caching` pinned;
- `--enable-prompt-tokens-details`, so every record's usage gets `cached_tokens`;
- the wave-1 DSpark budget otherwise unchanged.

`synthgen_run.py --serve-profile gen2` applies the profile. The wave config passes it as `aux.serve_profile`, which
defaults to `""` (= wave 1). Update the profile from the bench result before the re-enqueue, for example:
- `--max-num-batched-tokens 4096` if `gen2_mnbt4096` wins;
- `aux.concurrency=768` if `aff@768` wins without preemptions.

**Re-enqueue (wave 2 / the next host) from a NEW snapshot.** Never re-sync `autoexp_gen1` while its runs are queued:

```bash
# workstation, after the bench result is in teachers.yaml / committed
./sync_to_marenostrum.sh gen2
# MN5 login
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_gen2
cd $S && PYTHONPATH=. timeout 280 $R/autoexp_env/bin/python scripts/posttrain/traces/synthgen_run.py \
  --plan config/posttrain/synthgen/cool2t_v1.yaml --part S07 --tasks chat --group g1 --serve-profile=gen2 --dry-run | head -2
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 -C $S/config \
  --config-name experiments/korbi/posttrain/cool2t_genfleet_wave1_mn5 \
  aux.snapshot=$S aux.serve_profile=gen2 --yes
```

- The first line of the dry run prints the profile's engine flags and client env.
- Seeds, items and outputs are unchanged, so the runs continue the same shards.
- `serve_profile` goes into every segment's provenance (`segments/*.jsonl`), so wave-1 and wave-2 records stay
  separable.
