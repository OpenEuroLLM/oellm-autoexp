#!/usr/bin/env python3
"""Weighted average of N HF safetensors exports of one architecture, streamed
per tensor chunk.

    merge_hf.py --root EXPORT_ROOT --out NAME --weights linear IN1 IN2 ... INn

Inputs are export names under --root (or paths), OLDEST FIRST; the weights refer to that order.
--weights:
    uniform      1/n each (SMA)
    linear       proportional to 1, 2, ..., n (WMA: the newest checkpoint counts most)
    a,b,c,...    explicit (normalized by their sum)

The result is the correctly rounded weighted mean: sum(w_i * x_i) accumulated in float64 with the
UNNORMALIZED weights (1,1,1 or 1,2,..,n: exact for bf16 inputs), divided once by sum(w_i) and
rounded once to the stored dtype (round-to-nearest-even). So it does not depend on input order or
on how the weights are written, exact cancellations give 0 and exact ties go to even. (fp32
accumulation with per-term scaling, acc += f32(w_i) * x_i, got 0.035% of a 32B checkpoint's
elements wrong by 1 ulp or left ~1e-11 residuals; vanosch1's uniform sum-then-scale happens to be
exact. Verified bit-identical to his merge3 exports and to an independent reference on 674M
elements: dump/model_merging/verify_against_merge3.*.) Output keeps the shard layout and
non-weight files of the LAST input.
Written to NAME.partial and renamed when complete; `.convert_done` (the marker the FLAG prepare
stage waits for) and MERGE_INFO.json are written before the rename. Re-running on a finished
merge is a no-op; a leftover NAME.partial (interrupted run) is removed and redone.

MERGE_INFO.json also records `update_scale`: merging checkpoints theta_1..theta_n with weights
c_i equals keeping theta_1 and scaling every update between theta_{i-1} and theta_i by
sum_{k>=i} c_k (WSM, arXiv:2507.17634) -- i.e. the extra LR decay the merge applies on top of
the schedule the run actually trained with.

Tensor kinds (the oellm_ambitious exports carry all of them):
    BF16 / F32   merged as above, each kept in its own dtype (fp32 mHC coefficients, router weight
                 and expert bias stay fp32 -- never downcast)
    FP8 experts  a U8 (or F8_E4M3) tensor W with an F32 sibling W_scale of shape W[..., :-1] + [last / 128]
                 (export_ambitious.fp8_tiles: E4M3 of w / scale, scale = amax / 448 per 1 x 128 tile):
                 every input dequantized as the model does (bf16(e4m3 * scale), Megatron's
                 fp8_param_gather.dequantize_unpack), the weighted mean rounded once to bf16, then
                 re-quantized by fp8_tiles' rule (fresh scales) -- the export of the merged bf16 weight
    integers     (I64 token maps, other U8 / I32 / BOOL buffers) must be byte-identical in every input
                 and are copied; a mismatch is an error, never averaged
Every tensor is streamed in chunks of CHUNK elements (whole 128-element tiles for the FP8 experts), so
memory stays at a few GB however large a tensor is (an Engram table is 623M x 64 bf16 = 80 GB). The
FP8 pair of an expert stack (<= 1.2 GB of E4M3 bytes) is held until both of its tensors are written.
Dot files of the inputs (.export_done, .downstream_ready, ...) are not copied: they describe an input.

Based on vanosch1's uniform downstream_eval_32b/merge_hf.py (the merge3_116k_120k exports).
"""

import argparse
import contextlib
import glob
import json
import os
import shutil
import struct
import time

import numpy as np

CHUNK = 32 * 1024 * 1024  # elements per chunk (256 MiB of float64)
# integer / boolean tensors: copied, byte-identical in every input (element sizes)
INT_DTYPES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "U32": 4,
    "I32": 4,
    "U64": 8,
    "I64": 8,
}


def parse_weights(spec, n):
    """The UNNORMALIZED weights of a --weights spec."""
    if spec == "uniform":
        w = [1.0] * n
    elif spec == "linear":
        w = [float(i + 1) for i in range(n)]
    else:
        w = [float(x) for x in spec.split(",")]
        if len(w) != n:
            raise SystemExit(f"error: {len(w)} weights for {n} inputs")
    if min(w) < 0 or sum(w) <= 0:
        raise SystemExit(f"error: weights must be non-negative with a positive sum: {w}")
    return w


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def index_dir(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        h, base = header(f)
        for k, v in h.items():
            out[k] = (f, base, v)
    return out


def to_f64(raw, dtype):
    if dtype == "BF16":
        return (
            (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16)
            .view(np.float32)
            .astype(np.float64)
        )
    if dtype == "F32":
        return np.frombuffer(raw, np.float32).astype(np.float64)
    raise ValueError(f"unsupported dtype {dtype}")


def from_f64(x, dtype):
    """Round float64 to dtype ONCE, nearest-even (no double rounding through
    fp32)."""
    if not np.isfinite(x).all():
        raise ValueError("non-finite value in merge")
    if dtype == "F32":
        return x.astype(np.float32).tobytes()
    return bf16_bits_f64(x).tobytes()


def bf16_bits_f64(x):
    """float64 -> bf16 bit patterns (uint16), rounded once, nearest-even."""
    # bf16 keeps 7 of float64's 52 mantissa bits: round at bit 45 in float64, after which the value
    # is exact in fp32 and its top 16 bits are the bf16. Below fp32's normal range (|x| < 2^-126,
    # never a trained weight) the bit position is wrong; round those through fp32 instead.
    x = np.ascontiguousarray(x, dtype=np.float64)
    u = x.view(np.uint64)
    r = (
        (
            (u + np.uint64((1 << 44) - 1) + ((u >> np.uint64(45)) & np.uint64(1)))
            & ~np.uint64((1 << 45) - 1)
        )
        .view(np.float64)
        .astype(np.float32)
    )
    tiny = np.abs(x) < 2.0**-126
    if tiny.any():
        t = x[tiny].astype(np.float32).view(np.uint32)
        r[tiny] = ((t + 0x7FFF + ((t >> 16) & 1)) >> 16 << 16).astype(np.uint32).view(np.float32)
    return (r.view(np.uint32) >> 16).astype(np.uint16)


def bf16_round_f32(x):
    """float32 (finite) -> the float32 value of its bf16, nearest-even (torch's .to(torch.bfloat16))."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


# ---- FP8 (E4M3, float8_e4m3fn) expert tiles: export_ambitious.fp8_tiles / Megatron fp8_param_gather
FP8_BLOCK = 128
FP8_MAX = np.float32(448.0)
FP8_DTYPES = ("U8", "F8_E4M3")


def _e4m3_table():
    b = np.arange(256)
    e, m = (b >> 3) & 0xF, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0**-6, (1 + m / 8.0) * 2.0 ** (e - 7.0))
    v = np.where(b & 0x80, -v, v)
    v[(b & 0x7F) == 0x7F] = np.nan  # float8_e4m3fn: no inf, S.1111.111 is NaN
    return v.astype(np.float32)


E4M3 = _e4m3_table()  # code -> value (exact in fp32)


def e4m3_decode(raw):
    q = E4M3[np.frombuffer(raw, np.uint8)]
    if np.isnan(q).any():
        raise ValueError("NaN in an FP8 input")
    return q


def e4m3_encode(v):
    """float32 values in [-448, 448] -> E4M3 codes, nearest-even (torch's .to(float8_e4m3fn))."""
    v = np.ascontiguousarray(v, dtype=np.float32)
    u = v.view(np.uint32) & np.uint32(0x7FFFFFFF)
    # normals (|v| >= 2^-6): keep 3 of fp32's 23 mantissa bits (round at bit 20, nearest-even), then
    # rebias the exponent 127 -> 7; |v| <= 448 never rounds past 448
    r = (u + np.uint32((1 << 19) - 1) + ((u >> np.uint32(20)) & np.uint32(1))) >> np.uint32(20)
    normal = (r - np.uint32((127 - 7) << 3)).astype(np.uint8)
    # subnormals (|v| < 2^-6): multiples of 2^-9; 2^-6 itself is code 8, the smallest normal
    sub = np.rint(np.abs(v) * np.float32(512.0)).astype(np.uint8)
    code = np.where(u < np.uint32(0x3C800000), sub, normal)  # 0x3C800000 = 2^-6
    return code | (np.signbit(v).astype(np.uint8) << np.uint8(7))


def fp8_dequant(raw, scale_raw):
    """E4M3 bytes + their tiles' fp32 scales -> the model's weight (bf16(e4m3 * scale)) as float64."""
    q = e4m3_decode(raw).reshape(-1, FP8_BLOCK)
    s = np.frombuffer(scale_raw, np.float32).reshape(-1, 1)
    return bf16_round_f32(q * s).astype(np.float64).reshape(-1)


def fp8_quant(w_bf16_f32):
    """bf16 weights (as float32, whole tiles) -> (E4M3 codes [tiles, 128], fp32 scales [tiles, 1]),
    fp8_tiles' rule."""
    xb = w_bf16_f32.reshape(-1, FP8_BLOCK)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / FP8_MAX, np.float32(1.0)).astype(np.float32)
    q = np.clip(xb / scale, -FP8_MAX, FP8_MAX)
    return e4m3_encode(q), scale


def merge_fp8_chunk(raws, scale_raws, weights):
    """One chunk of whole tiles of an FP8 expert stack -> (E4M3 bytes, scale bytes) of the merge.
    Idempotent: identical inputs give back their own bytes (amax of bf16(e4m3 * scale) is the tile's
    bf16 amax again, so the scale and every code are reproduced)."""
    acc = np.zeros(len(raws[0]), np.float64)
    for raw, sraw, w in zip(raws, scale_raws, weights):
        acc += fp8_dequant(raw, sraw) if w == 1 else w * fp8_dequant(raw, sraw)
    acc /= sum(weights)
    merged = (bf16_bits_f64(acc).astype(np.uint32) << 16).view(np.float32)
    q, sc = fp8_quant(merged)
    return q.tobytes(), sc.tobytes()


def fp8_pairs(h):
    """{weight name: scale name} of the FP8 expert tensors of one export's tensor table."""
    out = {}
    for k, v in h.items():
        s = h.get(k + "_scale")
        if v["dtype"] in FP8_DTYPES and s is not None and s["dtype"] == "F32" and v["shape"]:
            shape = list(v["shape"])
            if shape[-1] % FP8_BLOCK == 0 and list(s["shape"]) == shape[:-1] + [
                shape[-1] // FP8_BLOCK
            ]:
                out[k] = k + "_scale"
    return out


def merge_chunk(raws, weights, dtype):
    """One chunk: raw bytes of each input -> bytes of the correctly rounded weighted mean."""
    acc = np.zeros(len(raws[0]) // (2 if dtype == "BF16" else 4), np.float64)
    for raw, w in zip(raws, weights):
        acc += w * to_f64(raw, dtype)
    acc /= sum(weights)
    return from_f64(acc, dtype)


class _Inputs:
    """Ranged reads of the inputs' tensors (one open handle per shard file)."""

    def __init__(self, idx, stack):
        self.idx, self.stack, self.handles = idx, stack, {}

    def read(self, k, s, e, isz):
        """Elements [s, e) of tensor k of every input, raw bytes."""
        out = []
        for i in self.idx:
            f, base, v = i[k]
            if f not in self.handles:
                self.handles[f] = self.stack.enter_context(open(f, "rb"))
            fh = self.handles[f]
            fh.seek(base + v["data_offsets"][0] + s * isz)
            out.append(fh.read((e - s) * isz))
        return out


def _nelem(v):
    return int(np.prod(v["shape"])) if v["shape"] else 1


def _merge_fp8_pair(src, w, scale, n, weights):
    """The merged FP8 pair of expert stack w: (E4M3 chunks, [scale bytes]), whole tiles per chunk."""
    chunk = max(FP8_BLOCK, CHUNK // FP8_BLOCK * FP8_BLOCK)
    qs, ss = [], []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        q, sc = merge_fp8_chunk(
            src.read(w, s, e, 1), src.read(scale, s // FP8_BLOCK, e // FP8_BLOCK, 4), weights
        )
        qs.append(q)
        ss.append(sc)
    return qs, [b"".join(ss)]


def _tensor_chunks(src, k, v, weights, pairs, scale_of, pending, counts):
    """The merged bytes of tensor k, chunk by chunk."""
    dtype, n = v["dtype"], _nelem(v)
    if k in pairs or k in scale_of:
        if k not in pending:  # the first half of an FP8 pair met: merge both, keep the other half
            w = k if k in pairs else scale_of[k]
            pending[w], pending[pairs[w]] = _merge_fp8_pair(
                src, w, pairs[w], _nelem(src.idx[-1][w][2]), weights
            )
            counts["fp8"] += 1
        yield from pending.pop(k)
    elif dtype in ("BF16", "F32"):
        isz = 2 if dtype == "BF16" else 4
        for s in range(0, n, CHUNK):
            yield merge_chunk(src.read(k, s, min(n, s + CHUNK), isz), weights, dtype)
    elif dtype in INT_DTYPES:
        isz = INT_DTYPES[dtype]
        for s in range(0, n, CHUNK):
            raws = src.read(k, s, min(n, s + CHUNK), isz)
            if any(r != raws[-1] for r in raws):
                raise SystemExit(
                    f"error: integer tensor {k} ({dtype}) differs between the inputs (elements from "
                    f"{s}): integers are copied, never averaged"
                )
            yield raws[-1]
        counts["int"] += 1
    else:
        raise SystemExit(f"error: {k}: unsupported dtype {dtype}")


def merge(out, ins, weights, label):
    idx = [index_dir(d) for d in ins]
    keys = set(idx[-1])
    if not keys:
        raise SystemExit(f"error: no safetensors in {ins[-1]}")
    for d, i in zip(ins, idx):
        if set(i) != keys:
            raise SystemExit(f"error: tensor names differ in {d}")
        for k in keys:
            a, b = i[k][2], idx[-1][k][2]
            if a["dtype"] != b["dtype"] or a["shape"] != b["shape"]:
                raise SystemExit(
                    f"error: {k} differs in {d}: {a['dtype']}{a['shape']} vs {b['dtype']}{b['shape']}"
                )
    pairs = fp8_pairs({k: v[2] for k, v in idx[-1].items()})
    scale_of = {s: w for w, s in pairs.items()}
    for k, (_, _, v) in idx[-1].items():
        if k not in pairs and v["dtype"] in ("F8_E4M3", "F8_E5M2"):
            raise SystemExit(
                f"error: {k}: {v['dtype']} without a matching F32 {k}_scale (1 x {FP8_BLOCK} tiles)"
            )
    os.makedirs(out)
    t0 = time.time()
    pending = {}  # tensor name -> merged chunks of the other half of an FP8 pair already merged
    counts = {"fp8": 0, "int": 0}
    with contextlib.ExitStack() as stack:
        src = _Inputs(idx, stack)
        for fpath in sorted(glob.glob(os.path.join(ins[-1], "*.safetensors"))):
            h, _ = header(fpath)
            meta = {"__metadata__": {"format": "pt", "merge": label}}
            off = 0
            names = sorted(h, key=lambda k: h[k]["data_offsets"][0])
            for k in names:
                size = h[k]["data_offsets"][1] - h[k]["data_offsets"][0]
                meta[k] = {
                    "dtype": h[k]["dtype"],
                    "shape": h[k]["shape"],
                    "data_offsets": [off, off + size],
                }
                off += size
            hb = json.dumps(meta, separators=(",", ":")).encode()
            hb += b" " * (-len(hb) % 8)
            with open(os.path.join(out, os.path.basename(fpath)), "wb") as fo:
                fo.write(struct.pack("<Q", len(hb)))
                fo.write(hb)
                for k in names:
                    for b in _tensor_chunks(
                        src, k, h[k], weights, pairs, scale_of, pending, counts
                    ):
                        fo.write(b)
            print(f"{os.path.basename(fpath)} done {time.time() - t0:.0f}s", flush=True)
    if pending:
        raise SystemExit(f"error: merged FP8 halves never written: {sorted(pending)}")
    for f in os.listdir(ins[-1]):
        src_f = os.path.join(ins[-1], f)
        # model code, config.json, tokenizer files of the newest input; its dot files (.export_done,
        # .downstream_ready, ...) describe that input, not the merge
        if (
            not f.endswith(".safetensors")
            and not f.startswith(".")
            and f != "MERGE_INFO.json"
            and os.path.isfile(src_f)
        ):
            shutil.copy2(src_f, out)
    newest = os.path.join(ins[-1], "config.json")
    for d in ins[:-1]:
        with open(os.path.join(d, "config.json"), "rb") as fa, open(newest, "rb") as fb:
            if fa.read() != fb.read():
                print(
                    f"warning: {d}/config.json differs from the newest input's (the newest is kept)"
                )
    print(
        f"{counts['fp8']} FP8 expert stacks re-quantized, {counts['int']} integer tensors verified identical "
        "and copied",
        flush=True,
    )
    return time.time() - t0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--root", default=".", help="directory the input names and --out are relative to"
    )
    p.add_argument("--out", required=True, help="name (or path) of the merged export")
    p.add_argument("--weights", default="uniform", help="uniform | linear | comma-separated list")
    p.add_argument("inputs", nargs="+", help="exports, oldest first")
    a = p.parse_args()

    ins = [os.path.join(a.root, d) for d in a.inputs]
    out = os.path.join(a.root, a.out)
    if len(ins) < 2:
        raise SystemExit("error: need at least 2 inputs")
    for d in ins:
        if not os.path.isfile(os.path.join(d, "config.json")):
            raise SystemExit(f"error: {d} is no complete HF export (no config.json)")
    weights = parse_weights(a.weights, len(ins))
    if os.path.exists(os.path.join(out, ".convert_done")):
        print(f"{out} already merged, skipping")
        return
    if os.path.exists(out):
        raise SystemExit(f"error: {out} exists without .convert_done -- not ours to overwrite")
    partial = out + ".partial"
    if os.path.exists(partial):
        print(f"removing {partial} left over from an interrupted merge")
        shutil.rmtree(partial)

    total = sum(weights)
    print(f"merge -> {out}")
    for d, w in zip(ins, weights):
        print(f"  {w / total:.4f}  {d}")
    label = f"{a.weights} mean of {len(ins)}"
    secs = merge(partial, ins, weights, label)
    info = {
        "inputs": [os.path.abspath(d) for d in ins],
        "weights_spec": a.weights,
        "weights": [w / total for w in weights],
        # update_scale[i]: factor on the updates between inputs i-1 and i (i >= 1); 1 before input 0
        "update_scale": [sum(weights[i:]) / total for i in range(1, len(ins))],
        "method": "sum(w_i x_i) in float64 / sum(w_i), rounded once to the stored dtype (nearest-even)",
        "fp8": "U8/F8_E4M3 + F32 *_scale pairs: inputs dequantized as bf16(e4m3 * scale), mean rounded to bf16, "
        "re-quantized with fresh 1 x 128 tiles (scale = amax / 448, E4M3 nearest-even)",
        "integers": "copied; byte-identical in every input (checked)",
    }
    with open(os.path.join(partial, "MERGE_INFO.json"), "w") as fo:
        json.dump(info, fo, indent=1)
    with open(os.path.join(partial, ".convert_done"), "w") as fo:
        fo.write(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    os.rename(partial, out)
    print(f"done in {secs:.0f}s -> {out}")


if __name__ == "__main__":
    main()
