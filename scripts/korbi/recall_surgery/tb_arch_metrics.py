"""Read per-layer architecture metrics out of the run's TensorBoard event files.

The arch metrics (megatron/core/transformer/arch_metrics.py) are written per layer when
--moe-per-layer-logging is on: arch/<name>/layer_<N>. The console line in the slurm log keeps
only the layer average, so this script parses the event files directly.

No tensorboard package is needed: TensorBoard event files are TFRecord-framed protobuf Events
(wall_time 1, step 2, summary 5 -> value 1 -> tag 2 / simple_value 3), parsed here by hand.

usage: python3 tb_arch_metrics.py <tb-dir> [prefix ...]
       python3 tb_arch_metrics.py <tb-dir> moe_act
"""
import glob
import os
import struct
import sys


def _varint(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        if not x & 0x80:
            return r, i
        s += 7


def _fields(b):
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v, i = b[i : i + 8], i + 8
        elif w == 2:
            ln, i = _varint(b, i)
            v, i = b[i : i + ln], i + ln
        elif w == 5:
            v, i = b[i : i + 4], i + 4
        else:
            raise ValueError(f"wire type {w}")
        yield f, w, v


def _event(rec):
    """(step, [(tag, float)]) of one Event record."""
    step, out = None, []
    for f, w, v in _fields(rec):
        if f == 2 and w == 0:
            step = v
        elif f == 5 and w == 2:
            for f2, w2, v2 in _fields(v):
                if f2 != 1 or w2 != 2:
                    continue
                tag = val = None
                for f3, w3, v3 in _fields(v2):
                    if f3 == 1 and w3 == 2:
                        tag = v3.decode("utf-8", "replace")
                    elif f3 == 2 and w3 == 5:
                        val = struct.unpack("<f", v3)[0]
                if tag is not None and val is not None:
                    out.append((tag, val))
    return step, out


def records(path):
    """Yield the payload of every TFRecord in the file."""
    with open(path, "rb") as fh:
        while True:
            head = fh.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = fh.read(n)
            if len(data) < n:
                return
            fh.read(4)  # data crc
            yield data


def main():
    tb_dir = sys.argv[1]
    prefixes = sys.argv[2:] or ["moe_act"]
    # tag -> layer -> step -> value
    got = {}
    for path in sorted(glob.glob(os.path.join(tb_dir, "*.tfevents.*"))):
        if not any(p.encode() in open(path, "rb").read() for p in prefixes):
            continue
        for rec in records(path):
            try:
                step, vals = _event(rec)
            except Exception:
                continue
            if step is None:
                continue
            for tag, val in vals:
                if "/layer_" in tag and any(p in tag for p in prefixes):
                    name, layer = tag.rsplit("/layer_", 1)
                    got.setdefault(name, {}).setdefault(int(layer), {})[step] = val
    for name in sorted(got):
        per_layer = got[name]
        steps = sorted({s for d in per_layer.values() for s in d})
        if not steps:
            continue
        last = steps[-1]
        vals = {layer: d[last] for layer, d in per_layer.items() if last in d}
        if not vals:
            continue
        top = sorted(vals.items(), key=lambda kv: -kv[1])[:6]
        print(f"== {name} at step {last}: n_layers={len(vals)} "
              f"mean={sum(vals.values()) / len(vals):.4g} max={top[0][1]:.4g}")
        print("   highest: " + "  ".join(f"L{l}={v:.4g}" for l, v in top))
        print("   lowest : " + "  ".join(f"L{l}={v:.4g}" for l, v in sorted(vals.items(), key=lambda kv: kv[1])[:4]))
        # time series of the layer-average and the max layer
        series = []
        for s in steps:
            v = [d[s] for d in per_layer.values() if s in d]
            series.append((s, sum(v) / len(v), max(v)))
        print("   series (step: mean / max): " + "  ".join(
            f"{s}:{m:.3g}/{mx:.3g}" for s, m, mx in series[-8:]))


if __name__ == "__main__":
    main()
