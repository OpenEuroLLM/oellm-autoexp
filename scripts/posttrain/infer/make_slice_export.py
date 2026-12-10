#!/usr/bin/env python3
"""A realistic-width slice of an ambitious export for profiling on one or two GPUs: the first N layers of the
real model (real weights, all 360 fp8 experts, real routers / mHC / CKDA / attention), its embedding, final norm
and output head, and the Engram tables cut to 1/shrink of their rows (the hash moduli shrink with them, so the
lookups stay in range). With N = 18 the v4b slice has the full model's layer mix at 1/6 scale (1 attention,
1 kvshare, 7 CKDA, 8 MoE, 1 Engram), so per-layer kernel shapes and costs are the 84B's.

    python make_slice_export.py <src export> <out dir> [--layers 18] [--shrink 16]

Resumable: one safetensors shard per layer, skipped when present (the MN5 login nodes kill a process after
300 s of CPU time; rerun to continue).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--shrink", type=int, default=16)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    n = a.layers
    old_sizes = list(cfg["engram_table_sizes"])
    new_sizes = [s // a.shrink for s in old_sizes]
    offsets = [0]
    for s in old_sizes[:-1]:
        offsets.append(offsets[-1] + s)
    keep = lambda d: {k: v for k, v in (d or {}).items() if int(k) < n}  # noqa: E731
    cfg["block_types"] = cfg["block_types"][:n]
    cfg["num_hidden_layers"] = n
    cfg["kv_share_sources"] = {k: v for k, v in keep(cfg.get("kv_share_sources")).items() if int(v) < n}
    cfg["kv_share_res_gate"] = {k: v for k, v in keep(cfg.get("kv_share_res_gate")).items()
                                if k in cfg["kv_share_sources"]}
    for key in ("engram_hash_multipliers", "engram_sign_multipliers"):
        if key in cfg:
            cfg[key] = keep(cfg[key])
    cfg["engram_table_sizes"] = new_sizes
    cfg["slice_of"] = {"export": str(src), "layers": n, "engram_shrink": a.shrink}
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    groups: dict[str, list[str]] = defaultdict(list)
    for name in idx:
        m = re.match(r"model\.layers\.(\d+)\.", name)
        if m:
            if int(m.group(1)) < n:
                groups[f"L{int(m.group(1)):03d}"].append(name)
        elif not name.startswith("mtp."):
            groups["base"].append(name)
    weight_map = {}
    for g, names in sorted(groups.items()):
        fn = f"model-{g}.safetensors"
        for name in names:
            weight_map[name] = fn
        if (out / fn).exists():
            continue
        tensors = {}
        for name in names:
            with safe_open(src / idx[name], "pt") as f:
                if name.endswith(".mixer.table"):
                    sl = f.get_slice(name)
                    parts = [sl[o : o + s] for o, s in zip(offsets, new_sizes)]
                    tensors[name] = torch.cat(parts).contiguous()
                else:
                    tensors[name] = f.get_tensor(name).contiguous()
        save_file(tensors, str(out / (fn + ".tmp")), metadata={"format": "pt"})
        (out / (fn + ".tmp")).rename(out / fn)
        print(f"wrote {fn} ({sum(t.numel() * t.element_size() for t in tensors.values()) / 2**30:.2f} GiB)",
              flush=True)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map},
                                                                  indent=1))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in (
                "config.json", "model.safetensors.index.json") and not f.name.startswith("."):
            shutil.copy2(f, out / f.name)
    print(f"slice export: {out} ({n} layers: {cfg['block_types']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
