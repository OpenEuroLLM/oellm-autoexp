"""Q1 (int4 experts / Engram, quant_probe.py's study) on the MareNostrum login node's four H100s, as a chain of short
processes: the login node kills every process at 300 s CPU time (limits.conf ``hard cpu 5``).

- ``plan``: placement of the export's tensors on the four GPUs (whole layers, balanced by bytes), the Engram rows the
  evaluation and calibration tokens hash to (exact: the rows depend on the token ids only), the manifest.
- Four owner processes (cuipc.py, no torch) hold one buffer per GPU and sleep (no CPU).
- ``run``: maps the buffers (CUDA IPC), builds the HF model on the meta device and binds every tensor to its view, then
  works through the task list (load, evaluate, quantize, ...) from ``state.json`` until its CPU budget is spent
  (exit 75: the driver starts the next process) or everything is done (exit 0). Tasks are idempotent; a killed one is
  redone.

Differences to quant_probe.py (which holds the experts in bf16 and needs a full node's host memory):
- Every int4 arm is stored exactly in the export's FP8 container: integer levels in [-15, 15] are E4M3 values, groups
  of 128 are the FP8 scale blocks. The forward is the export's own FP8 grouped GEMM.
- The Engram tables are FP8 (one scale per row, the export's inference format) and hold only the touched rows; the
  reference is the FP8 table, not bf16. Engram int4 arms are per row (64): asymmetric and symmetric.
- RTN asymmetric with clipping uses groups of 128 (the FP8 block), not 64.
- The original FP8 experts stay on the GPUs next to the working copy; GPTQ results and calibration inputs go to the
  output directory.

    quant_probe_login.py plan --model <export view> --out <dir> --data web_en=<prefix>,...
    quant_probe_login.py run  --model <export view> --out <dir> --data ...      (repeatedly, from quant_probe_login.sh)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cuipc  # noqa: E402

ALIGN = 512
GROUP = 128
FP8_BITS, SYM_BITS, ASYM_BITS = 8 + 32 / 128, 4 + 32 / 128, 4 + 36 / 128
ENGRAM_BITS = {"bf16": 16, "fp8": 8 + 32 / 64, "int4_asym64": 4 + 32 / 64, "int4_sym64": 4 + 16 / 64}
EXPERT_KEYS = ("gate_up_proj", "down_proj")


def cpu_used():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def log(msg):
    print(f"[q1 {time.strftime('%H:%M:%S')} cpu {cpu_used():.0f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- data
def data_batches(args):
    """{'eval': {dom: [ids]}, 'calib': {dom: [ids]}} (router_probe's document order: eval from the tail, calibration
    from the head, disjoint)."""
    from router_probe import batches

    longs = args.long.split(",")
    out = {"eval": {}, "calib": {}}
    for item in args.data.split(","):
        name, prefix = item.split("=", 1)
        long = name in longs
        seq, rows = (args.long_seq_len, 1) if long else (args.seq_len, args.rows)
        out["eval"][name] = list(batches(prefix, seq, rows, args.eval_batches, args.bos, "tail"))
        if not long:
            out["calib"][name] = list(batches(prefix, seq, rows, args.calib_batches, args.bos, "head"))
    return out


# --------------------------------------------------------------------------- model skeleton
def meta_model(view):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(view, trust_remote_code=True)
    cfg.engram_table_dtype = "fp8"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=torch.bfloat16)
    return model.eval()


def tensors(model):
    seen = {}
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t is not None and n not in seen:
            seen[n] = t
    return seen


def group_of(name):
    parts = name.split(".")
    if parts[0] == "model" and parts[1] == "layers":
        return int(parts[2])
    if parts[0] == "lm_head" or name.startswith("model.norm"):
        return "head"
    return "front"


def is_expert(name):
    return name.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj", "gate_up_proj_scale", "down_proj_scale")


def engram_modules(model):
    return {n: m for n, m in model.named_modules() if type(m).__name__.startswith("OellmEngram")}


def cmd_plan(args):
    import torch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = meta_model(args.model)
    idx = json.loads((Path(args.model) / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open

    # the Engram rows of every evaluation / calibration batch (the forward's own hash)
    data = data_batches(args)
    engram_rows, engram_values = {}, 0
    for prefix, mod in engram_modules(model).items():
        tm = None
        if getattr(mod, "token_map", None) is not None:
            with safe_open(str(Path(args.model) / idx[prefix + ".token_map"]), framework="pt") as f:
                tm = f.get_tensor(prefix + ".token_map")
        p = max(mod.orders) - 1
        rows = []
        for part in data.values():
            for bl in part.values():
                for ids in bl:
                    x = ids if tm is None else tm[ids]
                    shifted = torch.cat([x.new_zeros(x.shape[0], p), x.long() + 1], dim=1)
                    rows.append(torch.unique(mod._rows(shifted, ids.shape[1])))
        r = torch.unique(torch.cat(rows))
        torch.save(r, out / f"engram_rows_{prefix}.pt")
        engram_rows[prefix] = int(r.numel())
        engram_values += mod.table.numel()
        log(f"{prefix}: {r.numel():,} touched rows of {mod.table.shape[0]:,}")

    entries = []  # (name, group, dtype, shape, source)
    for n, t in tensors(model).items():
        g = group_of(n)
        prefix = n.rsplit(".", 1)[0]
        if prefix in engram_rows and n.endswith(".table"):
            r = engram_rows[prefix]
            entries += [(n, g, "uint8", [r, t.shape[1]], "engram"), (prefix + ".table_scale", g, "float32", [r], "engram"),
                        (n + "#rows", g, "int64", [r], "engram"), (n + "#bf16", g, "bfloat16", [r, t.shape[1]], "engram")]
            continue
        if prefix in engram_rows and n.endswith(".table_scale"):
            continue
        dt = str(t.dtype).replace("torch.", "")
        if n not in idx:
            raise KeyError(f"{n} is not in the export")
        entries.append((n, g, dt, list(t.shape), "copy"))
        if is_expert(n):
            entries.append((n + "#orig", g, dt, list(t.shape), "copy"))

    def nbytes(e):
        import math

        return math.prod(e[3]) * torch.empty(0, dtype=getattr(torch, e[2])).element_size()

    order = ["front"] + sorted({e[1] for e in entries if isinstance(e[1], int)}) + ["head"]
    size = {g: 0 for g in order}
    for e in entries:
        size[e[1]] += nbytes(e)
    total, n_gpu = sum(size.values()), args.gpus
    target = total / n_gpu
    gpu_of, used, gpu = {}, [0] * n_gpu, 0
    for g in order:
        b = size[g]
        while gpu < n_gpu - 1 and used[gpu] > 0 and used[gpu] + b / 2 > target:
            gpu += 1
        gpu_of[g] = gpu
        used[gpu] += b
    offs = [0] * n_gpu
    man = {"entries": {}, "engram_rows": engram_rows, "engram_values": engram_values,
           "gpu_of_layer": {str(k): v for k, v in gpu_of.items()}}
    for e in entries:
        g = gpu_of[e[1]]
        man["entries"][e[0]] = [g, offs[g], e[2], e[3], e[4]]
        offs[g] += -(-nbytes(e) // ALIGN) * ALIGN
    man["gpu_bytes"] = offs
    (out / "manifest.json").write_text(json.dumps(man))
    log(f"plan: {len(entries)} tensors, GiB per GPU {[round(o / 2**30, 1) for o in offs]}")


# --------------------------------------------------------------------------- the attached model
class Attached:
    def __init__(self, args):
        cuipc.blocking_sync(range(args.gpus))
        import torch

        self.torch = torch
        self.args = args
        self.out = Path(args.out)
        self.man = json.loads((self.out / "manifest.json").read_text())
        self.flat = {g: cuipc.attach(g, n, str(self.out / f"handle_gpu{g}.bin"))
                     for g, n in enumerate(self.man["gpu_bytes"]) if n}
        self.model = meta_model(args.model)
        self.idx = json.loads((Path(args.model) / "model.safetensors.index.json").read_text())["weight_map"]
        for mname, mod in self.model.named_modules():
            pre = mname + "." if mname else ""
            for pn, p in list(mod._parameters.items()):
                if p is not None:
                    mod._parameters[pn] = torch.nn.Parameter(self.view(pre + pn), requires_grad=False)
            for bn, b in list(mod._buffers.items()):
                if b is not None:
                    mod._buffers[bn] = self.view(pre + bn)
        left = [n for n, t in tensors(self.model).items() if t.device.type == "meta"]
        if left:
            raise RuntimeError(f"unbound tensors: {left[:5]}")
        self.engram = engram_modules(self.model)
        for prefix, mod in self.engram.items():
            mod.__dict__["_q1_rows"] = self.view(prefix + ".table#rows")
            mod._lookup = types.MethodType(_compact_lookup, mod)
        from router_probe import moe_layers

        self.moes = moe_layers(self.model)
        self.moe_names = [n for n, m in self.model.named_modules() if m in set(self.moes)]
        self.first_dev = self.model.model.embed_tokens.weight.device

    def view(self, name):
        torch = self.torch
        g, off, dt, shape, _ = self.man["entries"][name]
        dt = getattr(torch, dt)
        n = int(np.prod(shape)) * torch.empty(0, dtype=dt).element_size()
        return self.flat[g][off: off + n].view(dt).view(shape)

    def read(self, name, rows=None):
        """A tensor (or a row range) of the export, on the CPU."""
        from safetensors import safe_open

        with safe_open(str(Path(self.args.model) / self.idx[name]), framework="pt") as f:
            if rows is None:
                return f.get_tensor(name)
            return f.get_slice(name)[rows[0]: rows[1]]


def _compact_lookup(self, rows, dtype):
    """OellmEngram._lookup on the compact table: ``table`` holds the touched rows ``_q1_rows`` (sorted) only."""
    import torch

    keys = self.__dict__["_q1_rows"]
    r = rows.to(keys.device)
    i = torch.searchsorted(keys, r).clamp_(max=keys.numel() - 1)
    if not bool((keys[i] == r).all()):
        raise RuntimeError("an Engram row outside the planned set: the batches differ from the plan")
    q = self.table[i].view(torch.float8_e4m3fn).to(torch.float32)
    return (q * self.table_scale[i].float().unsqueeze(-1)).to(dtype)


# --------------------------------------------------------------------------- formats (exact in the FP8 container)
def to_fp8_container(qint, scale):
    """Integer levels (|q| <= 15, float) and their per-group scale -> (E4M3 bytes, scale)."""
    import torch

    return qint.to(torch.float8_e4m3fn).view(torch.uint8), scale


def decode(q, s):
    """E4M3 bytes [.., K] and scales [.., K/G] -> fp32, Megatron's decode (rounded once to bf16)."""
    import torch

    v = q.view(torch.float8_e4m3fn).float()
    g = v.shape[-1] // s.shape[-1]
    return (v.view(*v.shape[:-1], -1, g) * s.float()[..., None]).view(v.shape).to(torch.bfloat16).float()


def rtn_levels(w, group, sym, clip):
    """RTN int4 of [.., K] fp32 per group: (integer levels in [-15, 15], scale [.., K/group])."""
    import torch

    g = w.view(*w.shape[:-1], -1, group)
    ratios = torch.linspace(0.5, 1.0, 11).tolist() if clip else [1.0]
    best_q, best_s, best_e = None, None, None
    for r in ratios:
        if sym:
            s = (g.abs().amax(-1, keepdim=True) * r / 7.0).clamp(min=1e-12)
            q = (g / s).round().clamp(-8, 7)
        else:
            lo, hi = g.amin(-1, keepdim=True) * r, g.amax(-1, keepdim=True) * r
            s = ((hi - lo) / 15.0).clamp(min=1e-12)
            z = (-lo / s).round().clamp(0, 15)
            q = ((g / s).round() + z).clamp(0, 15) - z
        e = (q * s - g).square().sum(-1, keepdim=True)
        if best_q is None:
            best_q, best_s, best_e = q, s, e
        else:
            m = e < best_e
            best_q, best_s, best_e = torch.where(m, q, best_q), torch.where(m, s, best_s), torch.minimum(e, best_e)
    return best_q.view(w.shape), best_s[..., 0]


# --------------------------------------------------------------------------- the task runner
class Runner:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.state_path = self.out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "done": [], "layer_src": {}, "engram_src": {}, "nll": {}, "info": {}}
        self.done = set(self.state["done"])
        self.a = None
        self._data = None

    # state ------------------------------------------------------------------
    def save(self):
        self.state["done"] = sorted(self.done)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.state_path)

    @property
    def data(self):
        if self._data is None:
            self._data = data_batches(self.args)
        return self._data

    def attached(self):
        if self.a is None:
            t0 = time.time()
            self.a = Attached(self.args)
            log(f"attached ({time.time() - t0:.0f}s)")
        return self.a

    # task list --------------------------------------------------------------
    def tasks(self):
        a_man = json.loads((self.out / "manifest.json").read_text())
        n_moe = sum(1 for n in a_man["entries"] if n.endswith(".mixer.gate_up_proj"))
        eng = sorted(a_man["engram_rows"])
        ev = [(d, b) for d, n in self.eval_shape().items() for b in range(n)]
        T = []
        add = lambda tid, fn: T.append((tid, fn))  # noqa: E731
        # load
        add("load:small", self.load_small)
        for m in range(n_moe):
            add(f"load:experts:{m}", lambda m=m: self.load_experts(m))
        for k in eng:
            for c in range(-(-self.table_rows(k) // self.args.engram_chunk)):
                add(f"load:engram:{k}:{c}", lambda k=k, c=c: self.load_engram(k, c))

        want = None if self.args.arms == "all" else set(self.args.arms.split(","))

        def arm(name, src_of, engram=None):
            if name != "ref" and want is not None and name not in want and name.split("_")[0] not in want:
                return
            for m in range(n_moe):
                add(f"set:{name}:{m}", lambda m=m: self.set_layer(m, src_of(m)))
            for k in eng:
                add(f"eset:{name}:{k}", lambda k=k: self.set_engram(k, engram or "fp8"))
            for d, b in ev:
                add(f"eval:{name}:{d}:{b}", lambda d=d, b=b: self.evaluate(name, d, b))

        arm("ref", lambda m: "ref")
        for d, b in [(d, b) for d, n in self.calib_shape().items() for b in range(n)]:
            add(f"calib:{d}:{b}", lambda d=d, b=b: self.calib(d, b))
        arm("rtn_sym128", lambda m: "rtn_sym128")
        arm("rtn_asym128_clip", lambda m: "rtn_asym128_clip")
        for m in range(n_moe):
            add(f"gptq:{m}", lambda m=m: self.gptq(m))
        for kind in self.kinds():
            arm(kind, lambda m, kind=kind: kind)
        add("choose", lambda: self.choose(n_moe))
        arm("keep", lambda m: "keep")
        bounds = np.linspace(0, n_moe, self.args.sens_groups + 1).round().astype(int)
        groups = ([(0, self.args.keep_first)] if self.args.keep_first else []) + [
            (int(x), int(y)) for x, y in zip(bounds[:-1], bounds[1:])]
        for lo, hi in groups:
            arm(f"sens_{lo}-{hi - 1}", lambda m, lo=lo, hi=hi: "best" if lo <= m < hi else "ref")
        for fmt in ("int4_asym64", "int4_sym64"):
            arm(f"engram_{fmt}", lambda m: "ref", engram=fmt)
        arm("deploy", lambda m: "keep", engram="best_int4")
        add("summary", self.summary)
        return T

    def kinds(self):
        return [k for k in self.args.gptq_kinds.split(",") if k]

    def kind_spec(self, kind):
        """gptq_{sym|asym}128[_clip][_d<damping>] -> (symmetric, clip, damping)."""
        damp = self.args.damp
        for part in kind.split("_"):
            if part.startswith("d") and part[1:].replace(".", "").isdigit():
                damp = float(part[1:])
        return "_sym" in kind, "_clip" in kind, damp

    def eval_shape(self):
        return {item.split("=", 1)[0]: self.args.eval_batches for item in self.args.data.split(",")}

    def calib_shape(self):
        longs = self.args.long.split(",")
        return {d: self.args.calib_batches for d in (i.split("=", 1)[0] for i in self.args.data.split(","))
                if d not in longs}

    def table_rows(self, k):
        from safetensors import safe_open

        idx = json.loads((Path(self.args.model) / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(Path(self.args.model) / idx[k + ".table"]), framework="pt") as f:
            return f.get_slice(k + ".table").get_shape()[0]

    def run(self):
        budget = float(self.args.cpu_budget)
        for tid, fn in self.tasks():
            if tid in self.done:
                continue
            if cpu_used() > budget:
                log(f"CPU budget spent before {tid}: exit 75")
                self.save()
                return 75
            t0, c0 = time.time(), cpu_used()
            fn()
            self.done.add(tid)
            self.save()
            log(f"{tid} done ({time.time() - t0:.1f}s wall, {cpu_used() - c0:.1f}s cpu)")
        log("all tasks done")
        return 0

    # load -------------------------------------------------------------------
    def load_small(self):
        a = self.attached()
        torch = a.torch
        for n, (g, off, dt, shape, src) in a.man["entries"].items():
            if src != "copy" or is_expert(n.split("#")[0]):
                continue
            a.view(n).copy_(a.read(n).to(getattr(torch, dt)))
        for k in a.man["engram_rows"]:  # the compact tables' keys: the planned rows, sorted
            a.view(k + ".table#rows").copy_(torch.load(self.out / f"engram_rows_{k}.pt"))
        torch.cuda.synchronize()

    def load_experts(self, m):
        a = self.attached()
        name = a.moe_names[m]
        for key in EXPERT_KEYS:
            for n in (f"{name}.{key}", f"{name}.{key}_scale"):
                t = a.read(n)
                a.view(n + "#orig").copy_(t)
                a.view(n).copy_(t)
        a.torch.cuda.synchronize()
        self.state["layer_src"][str(m)] = "ref"

    def load_engram(self, k, c):
        a = self.attached()
        torch = a.torch
        rows = a.view(k + ".table#rows")
        n = self.table_rows(k)
        lo, hi = c * self.args.engram_chunk, min((c + 1) * self.args.engram_chunk, n)
        bounds = torch.tensor([lo, hi], device=rows.device)
        i0, i1 = torch.searchsorted(rows, bounds).tolist()
        if i1 > i0:
            x = a.read(k + ".table", (lo, hi)).to(rows.device)
            sel = x[rows[i0:i1] - lo]
            a.view(k + ".table#bf16")[i0:i1].copy_(sel)
            q, s = engram_format(sel, "fp8")
            a.view(k + ".table")[i0:i1].copy_(q)
            a.view(k + ".table_scale")[i0:i1].copy_(s)
        torch.cuda.synchronize()
        self.state["engram_src"][k] = "fp8"

    # arms -------------------------------------------------------------------
    def set_layer(self, m, src):
        if src == "best":
            src = self.state["info"]["best"]
        if self.state["layer_src"].get(str(m)) == src:
            return
        a = self.attached()
        torch = a.torch
        self.state["layer_src"][str(m)] = "dirty"
        self.save()
        name = a.moe_names[m]
        keep = set(self.state["info"].get("keep", {}).get(str(m), [])) if src == "keep" else set()
        base = self.state["info"].get("best") if src == "keep" else src
        gq = torch.load(self.out / "gptq" / f"{base}_{m}.pt") if base.startswith("gptq") else None
        for key in EXPERT_KEYS:
            wq, ws = a.view(f"{name}.{key}"), a.view(f"{name}.{key}_scale")
            oq, os_ = a.view(f"{name}.{key}#orig"), a.view(f"{name}.{key}_scale#orig")
            if src == "ref":
                wq.copy_(oq)
                ws.copy_(os_)
                continue
            e = wq.shape[0]
            for e0 in range(0, e, self.args.chunk):
                e1 = min(e0 + self.args.chunk, e)
                if gq is not None:
                    g = gq[key]
                    lv = unpack_levels(g["codes"][e0:e1].to(wq.device), g["zeros"], e0, e1, wq.device)
                    q, s = to_fp8_container(lv, g["scales"][e0:e1].to(wq.device))
                else:
                    w = decode(oq[e0:e1], os_[e0:e1])
                    lv, s = rtn_levels(w, GROUP, sym=base == "rtn_sym128", clip=base.endswith("_clip"))
                    q, s = to_fp8_container(lv, s)
                if keep:
                    mask = torch.tensor([x in keep for x in range(e0, e1)], device=wq.device)
                    q = torch.where(mask[:, None, None], oq[e0:e1], q)
                    s = torch.where(mask[:, None, None], os_[e0:e1], s)
                wq[e0:e1].copy_(q)
                ws[e0:e1].copy_(s)
        torch.cuda.synchronize()
        self.state["layer_src"][str(m)] = src

    def set_engram(self, k, fmt):
        if fmt == "best_int4":
            fmt = self.best_engram()
        if self.state["engram_src"].get(k) == fmt:
            return
        a = self.attached()
        self.state["engram_src"][k] = "dirty"
        self.save()
        src = a.view(k + ".table#bf16")
        q_all, s_all = a.view(k + ".table"), a.view(k + ".table_scale")
        step = 1 << 22
        for i in range(0, src.shape[0], step):
            q, s = engram_format(src[i: i + step], fmt)
            q_all[i: i + step].copy_(q)
            s_all[i: i + step].copy_(s)
        a.torch.cuda.synchronize()
        self.state["engram_src"][k] = fmt

    def best_engram(self):
        d = {f: self.mean_delta(f"engram_{f}") for f in ("int4_asym64", "int4_sym64")
             if f"engram_{f}" in self.state["nll"]}
        return min(d, key=d.get) if d else "int4_asym64"  # Q1 (2026-12-13): asym64 the better one

    def evaluate(self, arm, dom, b):
        from router_probe import nll

        a = self.attached()
        ids = self.data["eval"][dom][b]
        with a.torch.no_grad():
            tot, n = nll(a.model, ids, a.first_dev)
        self.state["nll"].setdefault(arm, {}).setdefault(dom, {})[str(b)] = [tot, n]

    def mean_delta(self, arm):
        r, x = self.state["nll"]["ref"], self.state["nll"][arm]
        ds = []
        for d in r:
            ra = sum(v[0] for v in r[d].values()) / sum(v[1] for v in r[d].values())
            xa = sum(v[0] for v in x[d].values()) / sum(v[1] for v in x[d].values())
            ds.append(xa - ra)
        return float(np.mean(ds))

    # calibration + GPTQ -----------------------------------------------------
    def calib(self, dom, b):
        a = self.attached()
        torch = a.torch
        cdir = self.out / "calib"
        cdir.mkdir(exist_ok=True)
        for m in range(len(a.moes)):
            if self.state["layer_src"].get(str(m)) != "ref":
                raise RuntimeError(f"calibration needs the FP8 experts; layer {m} is {self.state['layer_src'].get(str(m))}")
        hooks = []
        for m, moe in enumerate(a.moes):
            def hook(mod, inp, _m=m):
                x = inp[0]
                torch.save(x.reshape(-1, x.shape[-1]).to("cpu"), cdir / f"{_m}_{dom}_{b}.pt")
            hooks.append(moe.register_forward_pre_hook(hook))
        try:
            with torch.no_grad():
                a.model.model(input_ids=self.data["calib"][dom][b].to(a.first_dev))
        finally:
            for h in hooks:
                h.remove()

    def gptq(self, m):
        import quant_probe as qp
        from router_probe import gate_f32, selection_score

        a = self.attached()
        torch = a.torch
        moe = a.moes[m]
        name = a.moe_names[m]
        dev = moe.gate.device
        x = torch.cat([torch.load(self.out / "calib" / f"{m}_{d}_{b}.pt")
                       for d, n in self.calib_shape().items() for b in range(n)]).to(dev)
        with torch.no_grad():
            idx = selection_score(moe, x.float() @ gate_f32(moe).t()).topk(moe.top_k, dim=-1).indices
        flat = idx.flatten()
        order = torch.argsort(flat, stable=True)
        tokens = order // moe.top_k
        counts = torch.bincount(flat, minlength=moe.num_experts)
        offs = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).tolist()
        usage = counts.float() / counts.float().mean().clamp(min=1)
        mod = sys.modules[type(moe).__module__]
        gdir = self.out / "gptq"
        gdir.mkdir(exist_ok=True)
        info = {}
        if "rtn_asym128_clip" in self.state["nll"]:  # the damage of the best RTN arm too (keep / sens base)
            dmg = torch.zeros(moe.num_experts, device=dev)
            for e0 in range(0, moe.num_experts, self.args.chunk):
                e1 = min(e0 + self.args.chunk, moe.num_experts)
                wgu = decode(a.view(f"{name}.gate_up_proj#orig")[e0:e1], a.view(f"{name}.gate_up_proj_scale#orig")[e0:e1])
                wdn = decode(a.view(f"{name}.down_proj#orig")[e0:e1], a.view(f"{name}.down_proj_scale#orig")[e0:e1])
                lv, sc = rtn_levels(wgu, GROUP, sym=False, clip=True)
                qgu = (lv.view(*lv.shape[:-1], -1, GROUP) * sc[..., None]).view(lv.shape)
                lv, sc = rtn_levels(wdn, GROUP, sym=False, clip=True)
                qdn = (lv.view(*lv.shape[:-1], -1, GROUP) * sc[..., None]).view(lv.shape)
                for j, e in enumerate(range(e0, e1)):
                    xe = x[tokens[offs[e]: offs[e + 1]]]
                    if not xe.shape[0]:
                        continue
                    xf = xe.float()
                    hg = (xf.t() @ xf)[None]
                    g_, u_ = (xe @ qgu[j].to(torch.bfloat16).t()).chunk(2, dim=-1)
                    act = mod._swiglu(g_, u_, moe.limit, moe.expert_norm).float()
                    hd = (act.t() @ act)[None]
                    dmg[e] = (qp.rel_err((qgu[j] - wgu[j])[None], wgu[j][None], hg)
                              + qp.rel_err((qdn[j] - wdn[j])[None], wdn[j][None], hd))[0] * usage[e]
            info["rtn_asym128_clip"] = dmg.cpu().tolist()
        for kind in self.kinds():
            sym, clip, damp = self.kind_spec(kind)
            res = {k: {"codes": [], "scales": [], "zeros": []} for k in EXPERT_KEYS}
            dmg = torch.zeros(moe.num_experts, device=dev)
            for e0 in range(0, moe.num_experts, self.args.chunk):
                e1 = min(e0 + self.args.chunk, moe.num_experts)
                wgu = decode(a.view(f"{name}.gate_up_proj#orig")[e0:e1], a.view(f"{name}.gate_up_proj_scale#orig")[e0:e1])
                wdn = decode(a.view(f"{name}.down_proj#orig")[e0:e1], a.view(f"{name}.down_proj_scale#orig")[e0:e1])
                hgu = torch.zeros(e1 - e0, wgu.shape[-1], wgu.shape[-1], device=dev)
                xs = []
                for j, e in enumerate(range(e0, e1)):
                    xe = x[tokens[offs[e]: offs[e + 1]]]
                    xs.append(xe)
                    if xe.shape[0]:
                        xf = xe.float()
                        hgu[j] = xf.t() @ xf
                dgu, cgu, sgu, zgu = qp.gptq(wgu, hgu, GROUP, sym, damp, clip)
                hdn = torch.zeros(e1 - e0, wdn.shape[-1], wdn.shape[-1], device=dev)
                for j, xe in enumerate(xs):
                    if xe.shape[0]:
                        g_, u_ = (xe @ dgu[j].to(torch.bfloat16).t()).chunk(2, dim=-1)
                        act = mod._swiglu(g_, u_, moe.limit, moe.expert_norm).float()
                        hdn[j] = act.t() @ act
                ddn, cdn, sdn, zdn = qp.gptq(wdn, hdn, GROUP, sym, damp, clip)
                rg, rd = qp.rel_err(dgu - wgu, wgu, hgu), qp.rel_err(ddn - wdn, wdn, hdn)
                dmg[e0:e1] = (rg + rd) * usage[e0:e1]
                for key, c, s, z in ((EXPERT_KEYS[0], cgu, sgu, zgu), (EXPERT_KEYS[1], cdn, sdn, zdn)):
                    res[key]["codes"].append(qp.pack(c).cpu())
                    res[key]["scales"].append(s.cpu())
                    res[key]["zeros"].append(None if z is None else z.cpu())
                del hgu, hdn, dgu, ddn
            save = {k: {"codes": torch.cat(v["codes"]), "scales": torch.cat(v["scales"]),
                        "zeros": None if v["zeros"][0] is None else torch.cat(v["zeros"])} for k, v in res.items()}
            torch.save(save, gdir / f"{kind}_{m}.pt")
            info[kind] = dmg.cpu().tolist()
        self.state["info"].setdefault("damage", {})[str(m)] = info
        self.state["info"].setdefault("tokens", {})[str(m)] = counts.cpu().tolist()

    def choose(self, n_moe):
        have = self.state["info"]["damage"]["0"]
        kinds = [k for k in have if k in self.state["nll"]]
        best = min(kinds, key=self.mean_delta)
        n_exp = len(self.state["info"]["damage"]["0"][best])
        n_keep = max(1, int(round(self.args.keep_frac * n_exp)))
        keep = {}
        for m in range(n_moe):
            if m < self.args.keep_first:
                keep[str(m)] = list(range(n_exp))
            else:
                d = np.asarray(self.state["info"]["damage"][str(m)][best])
                keep[str(m)] = sorted(np.argsort(-d)[:n_keep].tolist())
        self.state["info"]["best"] = best
        self.state["info"]["keep"] = keep
        log(f"best arm {best} (of {kinds}); keep {n_keep} experts per layer + layers 0-{self.args.keep_first - 1}")

    # summary ----------------------------------------------------------------
    def summary(self):
        man = json.loads((self.out / "manifest.json").read_text())
        experts = [n for n in man["entries"] if is_expert(n) and "#" not in n and not n.endswith("_scale")]
        per_layer = {}
        for n in experts:
            g, off, dt, shape, _ = man["entries"][n]
            per_layer.setdefault(n.rsplit(".", 1)[0], 0)
            per_layer[n.rsplit(".", 1)[0]] += int(np.prod(shape[1:]))  # weights per expert
        names = sorted(per_layer, key=lambda s: int(s.split(".")[2]))
        n_exp = man["entries"][experts[0]][3][0]
        best = self.state["info"].get("best")
        keep = self.state["info"].get("keep", {})

        def gb(bits_of):
            return sum(per_layer[nm] * sum(bits_of(m, e) for e in range(n_exp)) for m, nm in enumerate(names)) / 8e9

        nll = self.state["nll"]
        kb = SYM_BITS if best and "_sym" in best else ASYM_BITS
        bits = {"ref": lambda m, e: FP8_BITS,
                "keep": lambda m, e: FP8_BITS if e in set(keep.get(str(m), [])) else kb}
        for arm_name in nll:
            if arm_name.startswith(("rtn_", "gptq_")):
                b_ = SYM_BITS if "_sym" in arm_name else ASYM_BITS
                bits[arm_name] = lambda m, e, b_=b_: b_
        ref = nll["ref"]
        doms = list(ref)
        lines = ["# Q1 (login node): int4 experts / Engram, validation NLL change vs the FP8 export", "",
                 f"Export {self.args.model}; Engram reference = FP8 table (one scale per row). Paired by token; "
                 "± = standard error over the evaluation batches. keep / sens base: "
                 f"{best}; keep = " + (f"layers 0-{self.args.keep_first - 1} + " if self.args.keep_first else "")
                 + f"the {self.args.keep_frac:.0%} most damaged experts per layer at FP8.", "",
                 "| arm | " + " | ".join(doms) + " | mean | experts GB |", "|---|" + "---:|" * (len(doms) + 2)]
        for arm, r in nll.items():
            cells, ds = [], []
            for d in doms:
                rb = [ref[d][k] for k in sorted(ref[d], key=int)]
                ra = sum(v[0] for v in rb) / sum(v[1] for v in rb)
                if arm == "ref":
                    cells.append(f"{ra:.4f}")
                    continue
                xb = [r[d][k] for k in sorted(r[d], key=int)]
                xa = sum(v[0] for v in xb) / sum(v[1] for v in xb)
                per = [x[0] / x[1] - y[0] / y[1] for x, y in zip(xb, rb)]
                se = float(np.std(per, ddof=1) / np.sqrt(len(per))) if len(per) > 1 else float("nan")
                ds.append(xa - ra)
                cells.append(f"{xa - ra:+.4f} ± {se:.4f}")
            sens = re.fullmatch(r"sens_(\d+)-(\d+)", arm)
            if sens:
                lo, hi = int(sens.group(1)), int(sens.group(2))
                bf = lambda m, e, lo=lo, hi=hi: kb if lo <= m <= hi else FP8_BITS  # noqa: E731
            elif arm.startswith("sens_"):
                bf = bits["ref"]
            elif arm.startswith("engram_"):
                bf = bits["ref"]
            elif arm == "deploy":
                bf = bits["keep"]
            else:
                bf = bits[arm]
            mean = f"{np.mean(ds):+.4f}" if ds else ""
            lines.append(f"| {arm} | " + " | ".join(cells) + f" | {mean} | {gb(bf):.1f} |")
        eng_total = man["engram_values"]
        lines += ["", f"Engram storage per format (all tables, {eng_total / 1e9:.0f}B values): " + ", ".join(
            f"{f} {eng_total * b / 8e9:.0f} GB" for f, b in ENGRAM_BITS.items())
            + f". deploy uses {self.best_engram() if 'engram_int4_asym64' in nll and 'engram_int4_sym64' in nll else '?'}."]
        (self.out / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


def unpack_levels(packed, zeros, e0, e1, dev):
    """Packed codes (0..15) of experts e0..e1 -> integer levels: code - 8 (symmetric) or code - zero (asymmetric)."""
    import torch

    b = packed.to(torch.int16)
    c = torch.stack([b & 0xF, b >> 4], -1).view(*packed.shape[:-1], -1).float()
    g = c.view(*c.shape[:-1], -1, GROUP)
    z = 8.0 if zeros is None else zeros[e0:e1].to(dev).float()[..., None]
    return (g - z).view(c.shape)


def engram_format(rows_bf16, fmt):
    """Rows [R, 64] -> (E4M3 bytes, one fp32 scale per row): fp8, or int4 levels (asymmetric / symmetric per row)."""
    import torch

    w = rows_bf16.float()
    if fmt == "fp8":
        s = (w.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-12)
        return (w / s).to(torch.float8_e4m3fn).view(torch.uint8), s[..., 0]
    if fmt == "int4_asym64":
        lv, s = rtn_levels(w, w.shape[-1], sym=False, clip=False)
    elif fmt == "int4_sym64":
        lv, s = rtn_levels(w, w.shape[-1], sym=True, clip=False)
    else:
        raise ValueError(fmt)
    return lv.to(torch.float8_e4m3fn).view(torch.uint8), s[..., 0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["plan", "run"])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--long", default="long_64k")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--long-seq-len", type=int, default=65536)
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--calib-batches", type=int, default=1)
    p.add_argument("--keep-frac", type=float, default=0.01)
    p.add_argument("--keep-first", type=int, default=3)
    p.add_argument("--sens-groups", type=int, default=6)
    p.add_argument("--chunk", type=int, default=48, help="experts per GPTQ / write batch")
    p.add_argument("--gptq-kinds", default="gptq_sym128,gptq_asym128",
                   help="gptq_{sym|asym}128[_clip][_d<damping>], comma separated")
    p.add_argument("--damp", type=float, default=0.01, help="GPTQ damping (relative to the mean diagonal)")
    p.add_argument("--arms", default="all", help="arm names / prefixes (rtn, gptq, keep, sens, engram, deploy)")
    p.add_argument("--engram-chunk", type=int, default=1 << 24, help="table rows per load task")
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--cpu-budget", type=float, default=200.0, help="s of CPU before handing over (limit 300)")
    p.add_argument("--bos", type=int, default=1)
    args = p.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
        return 0
    return Runner(args).run()


if __name__ == "__main__":
    sys.exit(main())
