#!/usr/bin/env python3
"""After a tranche part: stats + export per task, masked anneal shards per chat block, shard check, spot samples
and the kept-tokens-per-node-hour metric (docs/nucleus_hybrid_posttraining/synthgen_mn5.md §4).

    # inside a 1-node pool step (config/experiments/korbi/posttrain/synthgen_export_mn5.yaml), or for a look:
    python scripts/posttrain/traces/synthgen_export.py --plan config/posttrain/traces/synthgen_tranche1.yaml \
        --parts A [B C] [--dry-run]

Per task of the parts that has records (<out_root>/<task>/<gen>.jsonl):
  stats   synth_data.py stats / tool_traces.py stats -> <out_root>/<task>/stats_<name>.json
  export  kept rows -> <out_root>/_export/<name>/<task>.jsonl
Per chat block (the plan's task `block`; null = not tokenized, e.g. identity with placeholders):
  build   build_chat_mask_data.py over the block's exports (ALL parts' exports present, so a block that gets
          tasks from several parts stays one dataset) -> <chat_root>/<block>/<name> (rebuilt from scratch: the
          records grow between segments, the builder would skip complete shards of an older export)
  check   chat_shard_check.py scan + report over just these dirs (symlinked root under the state dir)
  spot    --spot random kept rows per block -> <state>/spot_<name>/<block>.jsonl (long texts cut) for reading
Metric: kept (train) tokens and loss tokens per part / node-hour of its segments (_runs/segments/part<X>.jsonl:
(end - start) x nodes; the server start-up is inside the segment, so it is counted).
Heavy steps run in the training image (transformers / tokenizer), like synthgen_run.py's tool clients.

Since the synthgen unification (M3) this is the plan's export pipeline (oellm_autoexp/synthgen/steps.py): a typed
plan's ``export.steps`` in their declared order, or the default steps above (the order this script hardcoded);
a pre-unification plan is converted (plan_from_legacy). Tasks with record steps (``task.steps``: filters,
verifiers) are exported from ``<stem>.steps.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthgen_run as sr  # noqa: E402

pt = sr.pt
ROOT = sr.ROOT
sys.path.insert(0, str(ROOT))
TOKENIZER = "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent"  # = steps.TOKENIZER
CHAT_ROOT = "/gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft_v1"


def in_image(argv: list[str], image: bool) -> list[str]:
    if not image:
        return [sys.executable, *argv]
    sing = pt.pick_singularity() or "singularity"
    return [sing, "exec", "-B", "/gpfs", str(pt.SIF), "env", f"PYTHONPATH={ROOT}", "python3", *argv]


def run(argv: list[str], a, check: bool = True) -> int:
    print("[export] $", " ".join(argv), flush=True)
    if a.dry_run:
        return 0
    rc = subprocess.run(argv, cwd=str(ROOT)).returncode
    if check and rc != 0:
        raise SystemExit(f"[export] failed rc={rc}: {argv[:6]}")
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--name", default=None, help="dataset dir name under each block (default: the plan's export.name)")
    ap.add_argument("--chat-root", default=CHAT_ROOT)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--state-dir", default="", help="default <out_root>/_runs")
    ap.add_argument("--spot", type=int, default=20)
    ap.add_argument("--spot-chars", type=int, default=3000)
    ap.add_argument("--no-image", action="store_true", help="run the steps with this python (tests)")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-merge", action="store_true", help="do not merge the shard outputs of sharded tasks")
    a = ap.parse_args(argv)
    image = not a.no_image
    from oellm_autoexp.synthgen import plan as sp
    from oellm_autoexp.synthgen import steps as st

    plan = sp.load_plan(a.plan)
    state = Path(a.state_dir or Path(plan.out_root) / "_runs")
    name = a.name or plan.export.name

    def cmd(argv: list[str], check: bool = True) -> int:
        return run(in_image(argv, image), a, check=check)

    ctx = st.ExportContext(plan=plan, parts=list(a.parts), name=name, state=state, chat_root=a.chat_root,
                           tokenizer=a.tokenizer, workers=a.workers, dry_run=a.dry_run, cmd=cmd)
    ctx.export_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(state / f"check_root_{name}", ignore_errors=True)
    if plan.export.steps:
        steps = plan.export.steps
    else:
        steps = st.default_export_steps()
        for c in steps:
            if isinstance(c, st.BuildMaskStepConfig):
                c.skip = a.skip_build
            if isinstance(c, st.SpotStepConfig):
                c.k, c.chars = a.spot, a.spot_chars
    # sharded tasks (fleet plans, part "shards"): merge the shard outputs into the task's file first
    merged = {}
    for t in ctx.tasks:
        if sp.is_sharded(t) and not a.no_merge:
            r = sp.merge_shards(plan, t, write=not a.dry_run)
            merged[t.name] = {k: r[k] for k in ("records", "attempted", "target", "missing", "incomplete")}
            print(f"[export] merged {t.name}: {r['records']} records from {r['shards']} shards", flush=True)
    if merged:
        ctx.report["merged_shards"] = merged
    report = st.run_pipeline(ctx, steps)
    dst = state / f"export_{name}_{''.join(a.parts)}.json"
    if not a.dry_run:
        dst.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
