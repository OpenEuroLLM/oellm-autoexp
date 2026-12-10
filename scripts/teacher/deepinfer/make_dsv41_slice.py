#!/usr/bin/env python3
"""A real-weight slice of DeepSeek-V4.1-Flash(-1017) for single-GPU engine benchmarks (vLLM now, DeepInfer if it
is ever built): a few decoder layers with all 384 MXFP4 experts, the real embedding / head / norm, the three DSpark
(mtp.*) stages and the vision tower, and a config whose cross-layer topology (KV sources, index sources, candidate
source, DSpark target layers) is remapped onto the kept layers.

Default layers 0,2,3,20,21,24 -> 0..5: one sliding-window layer, the ratio-2 KV+index source (orig 2) and one of
its consumers, the ratio-1 KV / index / candidate source (orig 20), a pure consumer (21) and a candidate-filtered
index source (24). Engram is dropped (engram_layer_ids = []): its two 101.5 GB shards are not complete on MN5.

    python make_dsv41_slice.py <src model dir> <out dir> [--layers 0,2,3,20,21,24]

Resumable: one safetensors shard per kept layer (+ one for the rest), skipped when present (MN5 login nodes kill a
process after 300 s of CPU time; rerun to continue).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--layers", default="0,2,3,20,21,24")
    ap.add_argument("--only", default=None, help="write only this shard name (e.g. layer3, rest); for parallel runs")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = [int(x) for x in a.layers.split(",")]
    new_of = {o: i for i, o in enumerate(keep)}
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg["text_config"]
    n_old = tc["num_hidden_layers"]
    n = len(keep)

    def remap(ids):
        return [new_of[i] for i in ids if i in new_of]

    cr = tc["compress_ratios"]
    tc_new = dict(tc)
    tc_new.update(
        num_hidden_layers=n,
        compress_ratios=[cr[o] for o in keep] + cr[n_old:],  # MTP entries stay at the end
        kv_source_layer_ids=remap(tc["kv_source_layer_ids"]),
        index_source_layer_ids=remap(tc["index_source_layer_ids"]),
        candidate_source_layer_id=new_of.get(tc["candidate_source_layer_id"], -1),
        engram_layer_ids=[],
        engram_num_embeddings=[],
        dspark_target_layer_ids=list(range(n - len(tc["dspark_target_layer_ids"]), n)),
    )
    # every compressed layer needs a KV source and an index source at or below it
    for i, r in enumerate(tc_new["compress_ratios"][:n]):
        if r > 0:
            assert any(s <= i for s in tc_new["kv_source_layer_ids"]), (i, tc_new["kv_source_layer_ids"])
            assert any(s <= i for s in tc_new["index_source_layer_ids"]), (i, tc_new["index_source_layer_ids"])
    cfg["text_config"] = tc_new
    cfg["slice_of"] = {"src": str(src), "layers": keep}

    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    groups: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)  # shard -> new name -> (old name, file)
    for name, f in idx.items():
        m = re.match(r"layers\.(\d+)\.(.*)", name)
        if m:
            o = int(m.group(1))
            if o not in new_of or m.group(2).startswith("engram."):
                continue
            groups[f"layer{new_of[o]}"][f"layers.{new_of[o]}.{m.group(2)}"] = (name, f)
        else:  # embed, head, norm, mtp.*, vision.*, aligner.*, image_*
            groups["rest"][name] = (name, f)

    wm = {}
    for shard, names in sorted(groups.items()):
        fn = f"model-{shard}.safetensors"
        for k in names:
            wm[k] = fn
        if (a.only and shard != a.only) or (out / fn).exists():
            continue
        tensors = {}
        by_file = defaultdict(list)
        for new, (old, f) in names.items():
            by_file[f].append((new, old))
        for f, pairs in by_file.items():
            with safe_open(str(src / f), framework="pt") as h:
                for new, old in pairs:
                    tensors[new] = h.get_tensor(old)
        tmp = out / (fn + ".tmp")
        save_file(tensors, str(tmp), metadata={"format": "pt"})
        tmp.rename(out / fn)
        print(f"wrote {fn}: {len(tensors)} tensors, {sum(t.numel() * t.element_size() for t in tensors.values()) / 1e9:.2f} GB",
              flush=True)

    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=1))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    for f in src.iterdir():  # tokenizer, chat template, encoding/, generation config
        if f.is_file() and not f.name.startswith("model") and f.name != "config.json":
            shutil.copy2(f, out / f.name)
        elif f.is_dir() and f.name in ("encoding",) and not (out / f.name).exists():
            shutil.copytree(f, out / f.name)
    done = all((out / f"model-{s}.safetensors").exists() for s in groups)
    print("SLICE COMPLETE" if done else "slice incomplete: rerun", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
