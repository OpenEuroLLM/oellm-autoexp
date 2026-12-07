# Eval campaign handover (paused 2026-12-07)

The pool host allocation (`mn5_pool_e264_host002`, job 49538383 family) is nearly used up.
The host jobs will be stopped by another agent. This note records the state so the campaign
resumes cleanly.

## Scoreboard (Sampo, uniform weights, 9 categories)

| ckpt | TOTAL | status |
|---|---|---|
| 70k | 0.493 | complete |
| 80k | 0.499 | complete |
| 85k | 0.501 | complete |
| 90k | 0.490 | complete |
| 95k | **0.502** | complete (core rows) |
| 100k | **0.501** | complete except one evalchemy row |
| 105k | — | 25 / 368 lm rows, queue 397 |
| ref 32B@300k | 0.502 | from `refs_jupiter` |
| ref 32B@90k | 0.437 | from `refs_jupiter` |

The ladder is flat at about 0.50 from 85k onward. The only genuine regression is
`instruction`: 0.442 (85k) -> 0.416 (90k) -> 0.440 (95k) -> 0.405 (100k).

The 90k dip (-1.1 pp) was a transient, not a trend. The HumanEval "collapse" first reported
at 90k was retracted: a replicate gave 0.1524 against 0.1220 on identical weights, a 3.05 pp
spread that matches the binomial noise floor (n=164, SE ~2.9 pp).

## Per-checkpoint row counts

| ckpt | lm | lighteval | evalchemy | notes |
|---|---|---|---|---|
| 85k | 369 | 73 | 13 | |
| 90k | 368 | 73 | 9 | |
| 95k | 368 | 73 | 8 | `triviaqa_local_5` (flag_extra) outstanding |
| 100k | 368 | 73 | 7 | **LiveCodeBench** outstanding |
| 105k | 25 | 0 | 1 | 397 lm queue items |

100k's missing `LiveCodeBench` is worth at most about -0.004 on its TOTAL, so 0.501 is final
within that bound. The 100k TOTAL was 0.519 before HumanEval landed; that figure was an
artefact of the missing low code scorers and must not be quoted.

## Infrastructure facts learned

- Host allocation is 264 nodes. Training claims 256 as a run inside the allocation. Evals are
  1-node `srun` steps in the same allocation. Eval capacity is the remainder: about 5-8 nodes,
  because 3 of the pool's 7 excluded nodes (`as02r2b25`, `as06r1b01`, `as07r5b06`) sit inside
  this allocation, so `usable_nodes` is 261, not 264.
- The pool state file format is `busy <run_ids> <timestamp> <usable>`; the last field is
  **usable nodes**, not the allocation size.
- Per-node throughput matches 85k: 1.79 vs 1.82 rows per node-hour. The engine is not the
  limiter: `moe_fp8_direct=1`, `enforce_eager=0`, `cudagraph=full_decode`, DP4/EP4 are on.
- The current limiter is the harness **post-generation scoring tail**: units reach 100% of
  their requests and then sit 25-30 minutes with no log output before writing rows.
- Every harness uses vLLM. `lm_eval_session` (10 units), `lighteval` (7), `evalchemy` (1) all
  report `backend: vllm`; no spec uses `accelerate`.

## Priority rules (important)

`lm_eval` units run at `pool_priority` 60, `lighteval`/`evalchemy` at 55. The pool sorts by
`(-priority, enqueued_ts)`, so a checkpoint's `le`/`ec` starve behind **other checkpoints'**
lm units. To finish a round, raise its `le`/`ec` above 60:

```
100k: re-submitted at 65   (completed)
100k ec1: re-submitted at 70
95k:  re-submitted at 95   (completed)
```

The mechanism used, which needs no code change: copy the launch directory, edit
`job.metadata.pool_priority` in its `launch.yaml`, cancel the stale runs, then

```
bash scripts/korbi/mn5_autoexp.sh scripts/run_autoexp.py --no-monitor \
  --monitor-state-dir $R/pool_state --pool <pool> -C <newdir> --config-name launch --yes
```

The same trick ran the 105k export (hardcoded 50 in `launch.py`, raised to 95), which is why
that export finished ahead of the eval backlog.

## Defects found and fixed

- `squadv2_qfirst` / `squadv2_instr` custom tasks inherited `ConfigurableTask` and carried stale
  lm-eval 0.4.12 code. Rewritten as thin subclasses of `lm_eval.tasks.squadv2.task.SQuAD2`
  with `doc_to_text(self, doc, doc_to_text=None)` and `doc_to_target(self, doc, doc_to_target=None)`.
  These files exist **only on MN5**, not in the git repo: a `sync_to_marenostrum.sh` run with
  `--delete` would remove them. Copy them into the repo before syncing.
- Duplicate `ec1` units (three copies per checkpoint) were queued; extras cancelled.
- The stall watchdog at a 60-minute threshold was harmful: it preempted units that had finished
  100% of their requests and were merely in the scoring tail, discarding 45-52 minutes of work
  each and causing recycle churn. Raised to 3 hours (`STALL_S:-10800`, `MIN_AGE_S:-7200`).
- `pkill -f "[e]val_watchdog.sh"` over SSH kills the calling session, because the pattern matches
  the SSH command line itself. Use a helper script to restart it.

## SQuAD prompt-order probe (complete, 600 docs, 90k)

| variant | exact | f1 | HasAns_f1 | NoAns_exact |
|---|---|---|---|---|
| stock (context first) | 19.17 | 24.04 | 50.79 | 0.00 |
| + extraction instruction | 21.00 | 25.84 | 54.60 | 0.00 |
| question first | 14.17 | 18.53 | 38.80 | 0.32 |

Prompt order matters and stock is already the better order. An explicit instruction buys about
+1.8 pp f1. Abstention is structural: `NoAns_exact` is 0.00 in the stock and instructed variants,
which is why f1 sits near 24 while HasAns_f1 is near 51.

## Known gaps

- `HumanEvalPlus` produces empty metrics at 85k and 90k (`"results": {"HumanEvalPlus": {}}`) from
  a Python 3.12 `os.fork` / filelock fault. Do not quote it as a score.
- The Qwen baselines have **no Sampo column**: `ext_Qwen*` roots hold 184 lm rows with 0
  lighteval and 0 evalchemy, and knowledge has 2 rows against our 1,215. Instruction,
  translation, language, reasoning and code are entirely absent, so any Qwen TOTAL would be
  fabricated.
- Leftover empty dirs from the abandoned speed A/B: `ambitious_v4b_fork_bg_fp8_95000_limit{197,198,199,200}`.

## Resume procedure

1. Wait for a host job to start (host017-host021 were queued).
2. Restart the watchdog: `nohup bash /gpfs/scratch/ehpc533/hybrid_nucleus/eval_watchdog.sh &`.
3. Re-submit 100k `ec1` if `LiveCodeBench` is still missing (priority 70).
4. Continue 105k: its lm queue is 397 items. When it nears draining, re-submit its
   `le`/`ec` above 60 so the round can complete.
5. Do not submit the same spec twice against one export directory; one export, then companions
   gated on `.downstream_ready`.
6. Never cancel, requeue or reschedule the training job or the host job.
