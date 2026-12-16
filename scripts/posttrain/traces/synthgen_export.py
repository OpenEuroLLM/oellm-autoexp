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
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthgen_run as sr  # noqa: E402

pt = sr.pt
ROOT = sr.ROOT
TOKENIZER = "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent"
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


def _cut(x, n: int):
    if isinstance(x, str):
        return x if len(x) <= n else x[: n // 2] + f" [... {len(x) - n} chars ...] " + x[-n // 2:]
    if isinstance(x, list):
        return [_cut(v, n) for v in x]
    if isinstance(x, dict):
        return {k: _cut(v, n) for k, v in x.items()}
    return x


def spot_rows(paths: list[Path], k: int, seed: int, cut: int) -> list[dict]:
    """k random rows over the files (reservoir sampling: one pass, bounded memory)."""
    rng = random.Random(seed)
    res: list[tuple[str, dict]] = []
    seen = 0
    for p in paths:
        with p.open() as f:
            for line in f:
                seen += 1
                if len(res) < k:
                    res.append((p.stem, line))
                else:
                    j = rng.randrange(seen)
                    if j < k:
                        res[j] = (p.stem, line)
    out = []
    for task, line in res:
        try:
            out.append({"task": task, **_cut(json.loads(line), cut)})
        except json.JSONDecodeError:
            pass
    return out


def node_hours(state: Path, part: str) -> tuple[float, int]:
    f = state / "segments" / f"part{part}.jsonl"
    total, n = 0.0, 0
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += (float(r["end"]) - float(r["start"])) / 3600 * len(r.get("provenance", {}).get("nodes") or [1])
            n += 1
    return total, n


def task_tokens(out: Path) -> dict[str, dict]:
    """{task: {tokens, loss_tokens}} of a built block dir: datamix.txt "<tokens> <prefix>" with prefix
    <task>_<k>_text_document, loss tokens from each shard's .lossmask.json (if it records them)."""
    res: dict[str, dict] = {}
    dm = out / "datamix.txt"
    if not dm.exists():
        return res
    for line in dm.read_text().splitlines():
        try:
            n, prefix = line.split(None, 1)
        except ValueError:
            continue
        task = Path(prefix).name.removesuffix("_text_document").rsplit("_", 1)[0]
        r = res.setdefault(task, {"tokens": 0, "loss_tokens": 0})
        r["tokens"] += int(n)
        try:
            side = json.loads(Path(prefix + ".lossmask.json").read_text())
            r["loss_tokens"] += int(side.get("loss_tokens") or side.get("stats", {}).get("loss_tokens") or 0)
        except (OSError, ValueError):
            pass
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--name", default="synth_ds41_t1", help="dataset dir name under each block")
    ap.add_argument("--chat-root", default=CHAT_ROOT)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--state-dir", default="", help="default <out_root>/_runs")
    ap.add_argument("--spot", type=int, default=20)
    ap.add_argument("--spot-chars", type=int, default=3000)
    ap.add_argument("--no-image", action="store_true", help="run the steps with this python (tests)")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    image = not a.no_image
    import yaml

    plan = yaml.safe_load(Path(a.plan).read_text())
    out_root = Path(plan["out_root"])
    state = Path(a.state_dir or out_root / "_runs")
    exp_dir = out_root / "_export" / a.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in plan["tasks"] if str(t.get("part")) in a.parts]
    report: dict = {"name": a.name, "parts": a.parts, "tasks": {}, "blocks": {}, "parts_metric": {}}

    for t in tasks:
        rec = sr.out_path(plan, t)
        if not rec.exists():
            print(f"[export] {t['name']}: no records yet", flush=True)
            continue
        tool = t["runner"] == "tool"
        cli = "scripts/posttrain/traces/tool_traces.py" if tool else "scripts/posttrain/traces/synth_data.py"
        st = rec.parent / f"stats_{a.name}.json"
        run(in_image([cli, "stats", "--records", str(rec), "--tokenizer", a.tokenizer, "--out", str(st)], image), a)
        ex = exp_dir / f"{t['name']}.jsonl"
        argv_ex = [cli, "export", "--records", str(rec), "--out", str(ex)]
        if ex.exists() and not a.dry_run:
            ex.unlink()  # the exporters append
        run(in_image(argv_ex, image), a)
        rows = sum(1 for _ in ex.open()) if ex.exists() else 0
        report["tasks"][t["name"]] = {"records": sr.count_records(rec), "kept_rows": rows,
                                      "block": t.get("block"), "stats": str(st)}

    # every task of the plan that has an export goes to its block (blocks span parts, e.g. B1 = nothink + chat)
    blocks: dict[str, list[Path]] = {}
    for t in plan["tasks"]:
        ex = exp_dir / f"{t['name']}.jsonl"
        if t.get("block") and ex.exists() and ex.stat().st_size > 0:
            blocks.setdefault(t["block"], []).append(ex)
    touched = {t.get("block") for t in tasks if t.get("block")}
    check_root = state / f"check_root_{a.name}"
    shutil.rmtree(check_root, ignore_errors=True)
    for block, files in sorted(blocks.items()):
        if block not in touched:
            continue
        out = Path(a.chat_root) / block / a.name
        if not a.skip_build:
            if out.exists() and not a.dry_run:
                assert out.name.startswith("synth_"), out  # never remove a non-synthetic dataset
                shutil.rmtree(out)
            argv_b = ["scripts/posttrain/anneal/build_chat_mask_data.py", "--out-dir", str(out), "--tokenizer",
                      a.tokenizer, "--workers", str(a.workers), "--valid-fraction", "0.002", "--valid-max", "500"]
            for f in files:
                argv_b += ["--input", str(f)]
            run(in_image(argv_b, image), a)
        man = out / "manifest.json"
        m = json.loads(man.read_text()) if man.exists() else {}
        for task, v in task_tokens(out).items():
            report["tasks"].setdefault(task, {}).update(v)
        report["blocks"][block] = {"dir": str(out), "inputs": [f.stem for f in files], "train": m.get("train"),
                                   "valid": m.get("valid"), "dropped": next((v for k, v in m.items() if k.startswith("dropped")), None),
                                   "modes": next((v for k, v in m.items() if k.startswith("mode flags")), None)}
        (check_root / block).mkdir(parents=True, exist_ok=True)
        link = check_root / block / a.name
        if not link.exists():
            link.symlink_to(out)
        sp = state / f"spot_{a.name}" / f"{block}.jsonl"
        sp.parent.mkdir(parents=True, exist_ok=True)
        if not a.dry_run:
            with sp.open("w") as f:
                for r in spot_rows(files, a.spot, seed=zlib.crc32(block.encode()), cut=a.spot_chars):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if report["blocks"]:
        cs = state / f"check_{a.name}"
        if not a.dry_run:
            shutil.rmtree(cs, ignore_errors=True)  # the shards were rebuilt
        while True:  # scan exits 3 while work is left
            rc = run(in_image(["scripts/posttrain/anneal/chat_shard_check.py", "scan", "--root", str(check_root),
                               "--state", str(cs)], image), a, check=False)
            if rc != 3:
                break
        run(in_image(["scripts/posttrain/anneal/chat_shard_check.py", "report", "--state", str(cs),
                      "--json", str(state / f"check_{a.name}.json")], image), a, check=False)

    for part in a.parts:
        nh, nseg = node_hours(state, part)
        per = {t["name"]: report["tasks"].get(t["name"], {}) for t in tasks if str(t.get("part")) == part}
        tok = sum(v.get("tokens", 0) for v in per.values())
        loss = sum(v.get("loss_tokens", 0) for v in per.values())
        report["parts_metric"][part] = {
            "segments": nseg, "node_hours": round(nh, 2), "gpu_hours": round(4 * nh, 1),
            "kept_tokens": tok, "kept_loss_tokens": loss,
            "kept_tokens_per_node_hour": round(tok / nh) if nh else None,
            "kept_loss_tokens_per_node_hour": round(loss / nh) if nh else None}
    dst = state / f"export_{a.name}_{''.join(a.parts)}.json"
    if not a.dry_run:
        dst.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
