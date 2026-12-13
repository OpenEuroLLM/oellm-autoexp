"""Q1 of the midtraining campaign: int4 storage of the routed experts (and the Engram tables) on an HF export of the
main run, as validation-NLL changes against the exported FP8 weights (docs/campaign_3b_hybrid_midtraining.md).

The experts are held in bf16 (the export's FP8 decoded exactly as Megatron does); every arm writes its fake-quantized
weights into them and runs the same evaluation batches, so the arms are paired token by token. Arms:

  ref               the FP8 export as is (bf16 decode)
  rtn_sym128        int4 symmetric RTN, groups of 128, scale = absmax / 7 (the lowbit_experts kernel format)
  rtn_asym64_clip   int4 asymmetric RTN, groups of 64, per-group clipping ratio by least squared error
  gptq_sym128       GPTQ (calibrated on real MoE inputs), kernel format
  gptq_asym128      GPTQ, asymmetric groups of 128 (scale + 4-bit zero point)
  keep              the better GPTQ arm, with MoE layers 0-2 and the --keep-frac most damaged experts of every
                    layer (relative output error on the calibration tokens x usage) left at FP8
  sens_<a>-<b>      the better GPTQ arm on MoE layers a..b only (everything else FP8): where the loss comes from
  engram_<fmt>      FP8 experts, the Engram tables fake-quantized: fp8 (one scale per row), int4_asym64 (scale +
                    zero per row), int4_sym32
  deploy            keep + the best int4 Engram format

GPTQ is batched over the experts of a layer: the gate|up Hessian from the tokens the router sends to each expert
(calibration batches from the head of each domain, disjoint from the evaluation batches from the tail), the down
Hessian from the SwiGLU output of the already quantized gate|up. All layers are calibrated on the FP8 model's
activations (not sequentially). Experts without calibration tokens fall back to RTN (identity Hessian).

Reported per arm and domain: the NLL change against ref with its standard error over the evaluation batches, the
storage of the routed experts (and Engram) in GB.

    python quant_probe.py --model <export> --out <dir> --data web_en=<prefix>,...,long_64k=<prefix>
    python quant_probe.py --tiny --out /tmp/x       # local check: reduced random model on the CPU
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from router_probe import batches, gate_f32, moe_layers, nll, selection_score  # noqa: E402

GU, DN = "gate_up_proj", "down_proj"
ENGRAM_FMTS = ("fp8", "int4_asym64", "int4_sym32")
CHUNK = 24  # experts per GPTQ batch and per weight write (the GPTQ cache is keyed by it)


# --------------------------------------------------------------------------- model
def load(args):
    if args.tiny:
        root = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(root / "experiment" / "013_hf_prefill_speed" / "scripts"))
        from tiny_model import build  # noqa: E402

        kinds = args.tiny_kinds.split(",")
        dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        model, _ = build(kinds, device=dev, num_experts=16, moe_intermediate_size=256)
        return model
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
    ).eval()


class Experts:
    """The routed experts of every MoE layer: the export's weights kept in host memory (FP8 bytes + scales, or
    bf16), the modules switched to bf16 buffers that each arm overwrites."""

    def __init__(self, model):
        self.moes = moe_layers(model)
        self.orig = []
        for moe in self.moes:
            keep = {}
            for name in (GU, DN):
                w = getattr(moe, name)
                dev = w.device
                if moe.fp8:
                    keep[name] = (w.data.cpu(), getattr(moe, name + "_scale").cpu(), moe.block)
                    moe._buffers.pop(name)
                    moe._buffers.pop(name + "_scale")
                    moe._buffers[name] = torch.empty(w.shape, dtype=torch.bfloat16, device=dev)
                else:
                    keep[name] = (w.data.cpu().clone(), None, None)
                del w
            moe.fp8 = False
            self.orig.append(keep)
        for m in range(len(self.moes)):
            self.write(m, lambda m_, n_, e0, w: w)

    def decoded(self, m, name, e0, e1, dev):
        """Experts e0..e1 of layer m in fp32 [E, N, K]: Megatron's FP8 decode (fp32 product, rounded to bf16)."""
        data, scale, block = self.orig[m][name]
        if scale is None:
            return data[e0:e1].to(dev).float()
        q = data[e0:e1].to(dev).view(torch.float8_e4m3fn).float()
        s = scale[e0:e1].to(dev).float()
        return (q.view(*q.shape[:-1], -1, block) * s[..., None]).view(q.shape).to(torch.bfloat16).float()

    def write(self, m, fn, chunk=CHUNK):
        """Layer m's experts := fn(m, name, e0, decoded fp32 [E, N, K]) in bf16."""
        moe = self.moes[m]
        for name in (GU, DN):
            dst = getattr(moe, name)
            for e0 in range(0, moe.num_experts, chunk):
                e1 = min(e0 + chunk, moe.num_experts)
                w = self.decoded(m, name, e0, e1, dst.device)
                dst.data[e0:e1].copy_(fn(m, name, e0, w).to(torch.bfloat16))


# --------------------------------------------------------------------------- quantizers ([E, N, K] fp32)
def _groups(w, g):
    return w.view(*w.shape[:-1], w.shape[-1] // g, g)


def params(w, sym):
    """Per-row scale / zero of one group ``w`` [..., g]."""
    if sym:
        return (w.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-12), None
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    s = ((hi - lo) / 15.0).clamp(min=1e-12)
    return s, (-lo / s).round().clamp(0, 15)


def params_clip(w, sym):
    """Per-row scale / zero of one group ``w`` [..., g] with the clipping ratio (0.5..1) of least squared error."""
    best = None
    for r in torch.linspace(0.5, 1.0, 11).tolist():
        if sym:
            s, z = (w.abs().amax(-1, keepdim=True) * r / 7.0).clamp(min=1e-12), None
        else:
            lo, hi = w.amin(-1, keepdim=True) * r, w.amax(-1, keepdim=True) * r
            s = ((hi - lo) / 15.0).clamp(min=1e-12)
            z = (-lo / s).round().clamp(0, 15)
        e = (fake(w, s, z)[0] - w).square().sum(-1, keepdim=True)
        if best is None:
            best = (s, z, e)
        else:
            m = e < best[2]
            best = (torch.where(m, s, best[0]), None if z is None else torch.where(m, z, best[1]),
                    torch.minimum(e, best[2]))
    return best[0], best[1]


def fake(w, s, z):
    """(dequantized, code 0..15)."""
    if z is None:
        q = (w / s).round().clamp(-8, 7)
        return q * s, q + 8
    q = (w / s).round().add(z).clamp(0, 15)
    return (q - z) * s, q


def rtn(w, group, sym, clip=False):
    g = _groups(w, group)
    if not clip:
        s, z = params(g, sym)
        return fake(g, s, z)[0].view(w.shape)
    best, err = None, None
    for r in torch.linspace(0.5, 1.0, 11).tolist():
        if sym:
            s, z = (g.abs().amax(-1, keepdim=True) * r / 7.0).clamp(min=1e-12), None
        else:
            lo, hi = g.amin(-1, keepdim=True) * r, g.amax(-1, keepdim=True) * r
            s = ((hi - lo) / 15.0).clamp(min=1e-12)
            z = (-lo / s).round().clamp(0, 15)
        d = fake(g, s, z)[0]
        e = (d - g).square().sum(-1, keepdim=True)
        if best is None:
            best, err = d, e
        else:
            better = e < err
            best, err = torch.where(better, d, best), torch.minimum(e, err)
    return best.view(w.shape)


def gptq(w, h, group, sym, damp=0.01, clip=False):
    """Batched GPTQ (no act-order, groups aligned to the blocks): ``w`` [E, N, K], ``h`` [E, K, K] (sum of x x^T).
    ``damp``: the diagonal added, relative to the mean diagonal; ``clip``: each group's range by params_clip.
    Returns (dequantized [E, N, K], codes uint8 [E, N, K], scales [E, N, K/g], zeros [E, N, K/g] or None)."""
    e, n, k = w.shape
    w = w.clone()
    diag = torch.diagonal(h, dim1=-2, dim2=-1)
    mean = diag.mean(-1)
    lam = torch.where(mean > 0, damp * mean, torch.ones_like(mean))
    # the factorizations in fp64 (the upper Cholesky of H^-1 fails in fp32 for near-singular expert Hessians); an
    # expert whose factorization still fails gets 10x more damping until both succeed
    hd = (h + torch.diag_embed(lam[:, None].expand(e, k) + (diag == 0) * lam[:, None])).double()
    for _ in range(8):
        chol, info = torch.linalg.cholesky_ex(hd)
        u, info2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(chol), upper=True)
        bad = (info > 0) | (info2 > 0) | ~torch.isfinite(u).flatten(1).all(-1)
        if not bool(bad.any()):
            break
        hd[bad] = hd[bad] + torch.diag_embed(lam[bad, None].expand(-1, k).double() * 10)
        lam = torch.where(bad, lam * 11, lam)
    else:
        raise RuntimeError(f"GPTQ: no positive-definite damping for {int(bad.sum())} experts")
    u = u.float()
    del hd, chol
    deq = torch.empty_like(w)
    codes = torch.empty(e, n, k, dtype=torch.uint8, device=w.device)
    scales = torch.empty(e, n, k // group, device=w.device)
    zeros = None if sym else torch.empty(e, n, k // group, dtype=torch.uint8, device=w.device)
    for gi, i1 in enumerate(range(0, k, group)):
        i2 = i1 + group
        w1 = w[:, :, i1:i2].clone()
        s, z = params_clip(w1, sym) if clip else params(w1, sym)
        scales[:, :, gi] = s[..., 0]
        if zeros is not None:
            zeros[:, :, gi] = z[..., 0].to(torch.uint8)
        err1 = torch.empty_like(w1)
        u1 = u[:, i1:i2, i1:i2]
        for i in range(group):
            col = w1[:, :, i : i + 1]
            d, c = fake(col, s, z)
            deq[:, :, i1 + i] = d[..., 0]
            codes[:, :, i1 + i] = c[..., 0].to(torch.uint8)
            err = (col[..., 0] - d[..., 0]) / u1[:, i, i][:, None]
            w1[:, :, i:] -= err[:, :, None] * u1[:, i, i:][:, None, :]
            err1[:, :, i] = err
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(err1, u[:, i1:i2, i2:])
    return deq, codes, scales, zeros


def pack(codes):
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()


def unpack(packed, scales, zeros, group):
    b = packed.to(torch.int16)
    q = torch.stack([b & 0xF, b >> 4], -1).view(*packed.shape[:-1], -1).float()
    q = _groups(q, group)
    z = 8.0 if zeros is None else zeros.float()[..., None]
    return ((q - z) * scales[..., None]).view(*packed.shape[:-1], -1)


def rel_err(dw, w, h):
    """tr(dW H dW^T) / tr(W H W^T) per expert (output error on the calibration tokens)."""
    num = (torch.bmm(dw, h) * dw).sum((-1, -2))
    den = (torch.bmm(w, h) * w).sum((-1, -2)).clamp(min=1e-30)
    return num / den


# --------------------------------------------------------------------------- calibration + GPTQ
class Capture:
    """Records every MoE layer's input (to host memory) while ``on``."""

    def __init__(self, moes):
        self.on, self.x = False, [[] for _ in moes]
        for m, moe in enumerate(moes):
            orig = moe.forward

            def fwd(x, _m=m, _orig=orig):
                if self.on:
                    self.x[_m].append(x.reshape(-1, x.shape[-1]).detach().to("cpu"))
                return _orig(x)

            moe.forward = fwd


def calibrate(model, ex: Experts, cap: Capture, kinds, group, out: Path):
    """GPTQ of every layer for each (name, sym) in ``kinds``; returns {kind: {(m, name): packed}} in host memory
    and {kind: [E] damage per layer}."""
    cache = {kind: {} for kind, _ in kinds}
    damage = {kind: [] for kind, _ in kinds}
    stats = []
    mod = sys.modules[type(ex.moes[0]).__module__]
    for m, moe in enumerate(ex.moes):
        t0 = time.time()
        dev = getattr(moe, GU).device
        x = torch.cat(cap.x[m]).to(dev)
        cap.x[m] = []
        with torch.no_grad():
            idx = selection_score(moe, x.float() @ gate_f32(moe).t()).topk(moe.top_k, dim=-1).indices
        flat = idx.flatten()
        order = torch.argsort(flat, stable=True)
        tokens = order // moe.top_k
        counts = torch.bincount(flat, minlength=moe.num_experts)
        offs = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).tolist()
        usage = counts.float() / counts.float().mean().clamp(min=1)
        for kind, sym in kinds:
            dmg = torch.zeros(moe.num_experts, device=dev)
            for e0 in range(0, moe.num_experts, CHUNK):
                e1 = min(e0 + CHUNK, moe.num_experts)
                wgu = ex.decoded(m, GU, e0, e1, dev)
                wdn = ex.decoded(m, DN, e0, e1, dev)
                k_gu, k_dn = wgu.shape[-1], wdn.shape[-1]
                hgu = torch.zeros(e1 - e0, k_gu, k_gu, device=dev)
                xs = []
                for j, e in enumerate(range(e0, e1)):
                    xe = x[tokens[offs[e] : offs[e + 1]]]
                    xs.append(xe)
                    if xe.shape[0]:
                        xf = xe.float()
                        hgu[j] = xf.t() @ xf
                dgu, cgu, sgu, zgu = gptq(wgu, hgu, group, sym)
                hdn = torch.zeros(e1 - e0, k_dn, k_dn, device=dev)
                for j, xe in enumerate(xs):
                    if xe.shape[0]:
                        g, u = (xe @ dgu[j].to(torch.bfloat16).t()).chunk(2, dim=-1)
                        a = mod._swiglu(g, u, moe.limit, moe.expert_norm).float()
                        hdn[j] = a.t() @ a
                ddn, cdn, sdn, zdn = gptq(wdn, hdn, group, sym)
                rg, rd = rel_err(dgu - wgu, wgu, hgu), rel_err(ddn - wdn, wdn, hdn)
                dmg[e0:e1] = (rg + rd) * usage[e0:e1]
                for name, c, s, z in ((GU, cgu, sgu, zgu), (DN, cdn, sdn, zdn)):
                    ent = cache[kind].setdefault((m, name), [])
                    ent.append((e0, pack(c).cpu(), s.cpu(), None if z is None else z.cpu()))
                stats.append({"kind": kind, "layer": m, "e0": e0, "rel_gu": rg.tolist(), "rel_dn": rd.tolist(),
                              "tokens": counts[e0:e1].tolist()})
            damage[kind].append(dmg.cpu())
        del x
        print(f"[calib] MoE layer {m}: {int(counts.sum()) // moe.top_k} tokens, GPTQ {time.time() - t0:.1f}s",
              flush=True)
    (out / "gptq_stats.json").write_text(json.dumps(stats))
    return cache, damage


def from_cache(cache_kind, group):
    def fn(m, name, e0, w):
        for c0, packed, s, z in cache_kind[(m, name)]:
            if c0 == e0:
                return unpack(packed.to(w.device), s.to(w.device), None if z is None else z.to(w.device), group)
        raise KeyError((m, name, e0))

    return fn


# --------------------------------------------------------------------------- Engram tables
def engram_tables(model):
    names = {}
    for n, p in list(model.named_parameters()) + list(model.named_buffers()):
        names[id(p)] = n
    out = []
    for mod in model.modules():
        if type(mod).__name__.startswith("OellmEngram") and getattr(mod, "table", None) is not None:
            if getattr(mod, "table_dtype", "bf16") == "fp8":
                raise ValueError("an fp8 Engram table: the probe needs the bf16 export")
            out.append((names.get(id(mod.table)), mod.table))
    return out


class EngramStore:
    """Fake-quantizes the Engram tables in place; restores them from the export's safetensors (or a host copy for
    small tables)."""

    def __init__(self, model, export: str | None, dev):
        self.tables = engram_tables(model)
        self.export, self.dev = export, dev
        self.backup = None
        if export is None or sum(t.numel() for _, t in self.tables) < 2**31:
            self.backup = [t.data.detach().cpu().clone() for _, t in self.tables]
        else:
            idx = json.loads((Path(export) / "model.safetensors.index.json").read_text())["weight_map"]
            self.files = [str(Path(export) / idx[n]) for n, _ in self.tables]

    def restore(self, rows=1 << 24):
        if self.backup is not None:
            for (_, t), b in zip(self.tables, self.backup):
                t.data.copy_(b.to(t.device))
            return
        from safetensors import safe_open

        for (name, t), f in zip(self.tables, self.files):
            with safe_open(f, framework="pt") as fh:
                sl = fh.get_slice(name)
                for a in range(0, t.shape[0], rows):
                    b = min(a + rows, t.shape[0])
                    t.data[a:b].copy_(sl[a:b])

    def apply(self, fmt, rows=1 << 22):
        for _, t in self.tables:
            for a in range(0, t.shape[0], rows):
                b = min(a + rows, t.shape[0])
                w = t.data[a:b].to(self.dev).float()
                if fmt == "fp8":
                    s = (w.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-12)
                    d = (w / s).to(torch.float8_e4m3fn).float() * s
                elif fmt == "int4_asym64":
                    d = rtn(w, w.shape[-1], sym=False)
                elif fmt == "int4_sym32":
                    d = rtn(w, 32, sym=True)
                else:
                    raise ValueError(fmt)
                t.data[a:b].copy_(d.to(t.dtype).to(t.device))

    @staticmethod
    def gbytes(model, fmt):
        n = sum(t.numel() for _, t in engram_tables(model))
        bits = {"bf16": 16, "fp8": 8 + 32 / 64, "int4_asym64": 4 + 32 / 64, "int4_sym32": 4 + 16 / 32}[fmt]
        return n * bits / 8 / 1e9


# --------------------------------------------------------------------------- evaluation
def eval_sets(args, part, n_batches):
    out = {}
    for item in args.data.split(","):
        name, prefix = item.split("=", 1)
        long = name in args.long.split(",")
        seq, rows = (args.long_seq_len, 1) if long else (args.seq_len, args.rows)
        out[name] = list(batches(prefix, seq, rows, n_batches, args.bos, part))
    return out


def evaluate(model, data, first_dev):
    """{domain: [(nll sum, tokens) per batch]}."""
    return {dom: [nll(model, ids, first_dev) for ids in bl] for dom, bl in data.items()}


def expert_gbytes(ex: Experts, plan_bits):
    """plan_bits(m) -> bits per weight of each expert [E] (incl. scales)."""
    tot = 0.0
    for m, moe in enumerate(ex.moes):
        per = sum(getattr(moe, n)[0].numel() for n in (GU, DN))
        tot += float(plan_bits(m).sum()) * per / 8
    return tot / 1e9


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--cpu", action="store_true", help="--tiny on the CPU (no CKDA there: fla needs a GPU)")
    p.add_argument("--tiny-kinds", default="attention,moe,engram,ckda,moe,ckda,moe,attention,moe,ckda,moe,moe,moe")
    p.add_argument("--data", default="random=random")
    p.add_argument("--long", default="long_64k")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--long-seq-len", type=int, default=65536)
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--eval-batches", type=int, default=4, help="per domain, from the tail of the document order")
    p.add_argument("--calib-batches", type=int, default=1, help="per short domain, from the head")
    p.add_argument("--group", type=int, default=128, help="GPTQ group")
    p.add_argument("--keep-frac", type=float, default=0.01)
    p.add_argument("--keep-first", type=int, default=3, help="MoE layers left at FP8 in 'keep'")
    p.add_argument("--sens-groups", type=int, default=6)
    p.add_argument("--arms", default="all", help="comma list (default: all)")
    p.add_argument("--bos", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=1))
    t_start = time.time()
    model = load(args)
    first_dev = next(model.parameters()).device
    print(f"[quant] model loaded in {time.time() - t_start:.0f}s", flush=True)
    want = None if args.arms == "all" else set(args.arms.split(","))

    data = eval_sets(args, "tail", args.eval_batches)
    calib = {d: bl for d, bl in eval_sets(args, "head", args.calib_batches).items()
             if d not in args.long.split(",")}
    parity_ids = next(bl[0] for bl in data.values() if bl)
    native = nll(model, parity_ids, first_dev)
    ex = Experts(model)
    mine = nll(model, parity_ids, first_dev)
    print(f"[quant] parity: native FP8 path {native[0] / native[1]:.6f}  bf16-decoded experts "
          f"{mine[0] / mine[1]:.6f}", flush=True)
    n_moe = len(ex.moes)
    n_exp = ex.moes[0].num_experts
    results = {"parity": {"native": native[0] / native[1], "bf16": mine[0] / mine[1]}, "arms": {}}

    def run(name, gb, extra=None):
        t0 = time.time()
        r = evaluate(model, data, first_dev)
        results["arms"][name] = {"batches": r, "expert_gb": gb, **(extra or {})}
        (args.out / "results.json").write_text(json.dumps(results, indent=1))
        ref = results["arms"].get("ref")
        msg = []
        for dom, bl in r.items():
            v = sum(a for a, _ in bl) / sum(c for _, c in bl)
            if ref and name != "ref":
                base = sum(a for a, _ in ref["batches"][dom]) / sum(c for _, c in ref["batches"][dom])
                msg.append(f"{dom} {v - base:+.4f}")
            else:
                msg.append(f"{dom} {v:.4f}")
        print(f"[quant] {name}: {' '.join(msg)}  experts {gb:.1f} GB  ({time.time() - t0:.0f}s)", flush=True)

    def bits_all(b):
        return lambda m: torch.full((n_exp,), b)

    fp8_bits, sym_bits = 8 + 32 / 128, 4 + 32 / args.group
    asym_bits = 4 + (32 + 4) / args.group

    def set_all(fn):
        for m in range(n_moe):
            ex.write(m, fn)

    ref_fn = lambda m, n, e0, w: w  # noqa: E731

    # ref (+ the calibration capture on the FP8 model)
    cap = Capture(ex.moes)
    run("ref", expert_gbytes(ex, bits_all(fp8_bits)))
    cap.on = True
    for bl in calib.values():
        for ids in bl:
            with torch.no_grad():
                model.model(input_ids=ids.to(first_dev))
    cap.on = False

    def on(name):
        return want is None or name in want

    if on("rtn_sym128"):
        set_all(lambda m, n, e0, w: rtn(w, 128, sym=True))
        run("rtn_sym128", expert_gbytes(ex, bits_all(4 + 32 / 128)))
    if on("rtn_asym64_clip"):
        set_all(lambda m, n, e0, w: rtn(w, 64, sym=False, clip=True))
        run("rtn_asym64_clip", expert_gbytes(ex, bits_all(4 + 36 / 64)))

    kinds = [("gptq_sym128", True), ("gptq_asym128", False)]
    cache, damage = calibrate(model, ex, cap, kinds, args.group, args.out)
    for kind, sym in kinds:
        set_all(from_cache(cache[kind], args.group))
        run(kind, expert_gbytes(ex, bits_all(sym_bits if sym else asym_bits)))

    def mean_delta(name):
        a, r = results["arms"][name]["batches"], results["arms"]["ref"]["batches"]
        ds = [sum(x for x, _ in a[d]) / sum(c for _, c in a[d]) - sum(x for x, _ in r[d]) / sum(c for _, c in r[d])
              for d in a]
        return float(np.mean(ds))

    best = min((k for k, _ in kinds), key=mean_delta)
    best_bits = sym_bits if best == "gptq_sym128" else asym_bits
    best_fn = from_cache(cache[best], args.group)
    for k in [k for k in cache if k != best]:  # host memory: ~42 GB per cached arm at v4 size
        del cache[k]
    print(f"[quant] best GPTQ arm: {best}", flush=True)

    n_keep = max(1, int(round(args.keep_frac * n_exp)))
    keep_sets = []
    for m in range(n_moe):
        if m < args.keep_first:
            keep_sets.append(set(range(n_exp)))
        else:
            keep_sets.append(set(torch.topk(damage[best][m], n_keep).indices.tolist()))

    def keep_fn(m, name, e0, w):
        q = best_fn(m, name, e0, w)
        mask = torch.tensor([e in keep_sets[m] for e in range(e0, e0 + w.shape[0])], device=w.device)
        return torch.where(mask[:, None, None], w, q)

    def keep_bits(m):
        return torch.tensor([fp8_bits if e in keep_sets[m] else best_bits for e in range(n_exp)])

    if on("keep") or on("deploy"):
        set_all(keep_fn)
        run("keep", expert_gbytes(ex, keep_bits), {"base": best, "kept": [sorted(s) for s in keep_sets]})

    bounds = np.linspace(0, n_moe, args.sens_groups + 1).round().astype(int)
    groups = [(0, args.keep_first)] + [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]
    for a, b in groups:
        name = f"sens_{a}-{b - 1}"
        if not on(name) and not on("sens"):
            continue
        for m in range(n_moe):
            ex.write(m, best_fn if a <= m < b else ref_fn)
        run(name, expert_gbytes(ex, lambda m: torch.full((n_exp,), best_bits if a <= m < b else fp8_bits)),
            {"base": best})

    store = EngramStore(model, None if args.tiny else args.model, first_dev)
    if store.tables:
        set_all(ref_fn)
        eng = {}
        for fmt in ENGRAM_FMTS:
            if not on(f"engram_{fmt}") and not on("engram") and not on("deploy"):
                continue
            store.apply(fmt)
            run(f"engram_{fmt}", expert_gbytes(ex, bits_all(fp8_bits)),
                {"engram_gb": EngramStore.gbytes(model, fmt), "engram_bf16_gb": EngramStore.gbytes(model, "bf16")})
            eng[fmt] = mean_delta(f"engram_{fmt}")
            store.restore()
        int4 = [f for f in eng if f.startswith("int4")]
        if on("deploy") and int4:
            fmt = min(int4, key=eng.get)
            set_all(keep_fn)
            store.apply(fmt)
            run("deploy", expert_gbytes(ex, keep_bits),
                {"base": best, "engram": fmt, "engram_gb": EngramStore.gbytes(model, fmt)})
            store.restore()

    write_summary(results, args.out)
    print(f"[quant] done in {time.time() - t_start:.0f}s", flush=True)


def write_summary(results, out: Path):
    arms = results["arms"]
    ref = arms["ref"]["batches"]
    doms = list(ref)
    lines = [
        "# Q1: int4 expert / Engram storage, validation NLL change vs the FP8 export",
        "",
        f"Parity: native FP8 path {results['parity']['native']:.5f}, bf16-decoded experts "
        f"{results['parity']['bf16']:.5f}. Paired by token; ± = standard error over the evaluation batches.",
        "",
        "| arm | " + " | ".join(doms) + " | mean | experts GB | Engram GB |",
        "|---|" + "---:|" * (len(doms) + 3),
    ]
    for name, r in arms.items():
        cells, ds = [], []
        for d in doms:
            if name == "ref":
                v = sum(a for a, _ in ref[d]) / sum(c for _, c in ref[d])
                cells.append(f"{v:.4f}")
                continue
            per = [a / c - ra / rc for (a, c), (ra, rc) in zip(r["batches"][d], ref[d])]
            tot = sum(a for a, _ in r["batches"][d]) / sum(c for _, c in r["batches"][d]) - \
                sum(a for a, _ in ref[d]) / sum(c for _, c in ref[d])
            se = float(np.std(per, ddof=1) / np.sqrt(len(per))) if len(per) > 1 else float("nan")
            ds.append(tot)
            cells.append(f"{tot:+.4f} ± {se:.4f}")
        mean = f"{np.mean(ds):+.4f}" if ds else ""
        eng = f"{r['engram_gb']:.1f}" if "engram_gb" in r else ""
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {mean} | {r['expert_gb']:.1f} | {eng} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
