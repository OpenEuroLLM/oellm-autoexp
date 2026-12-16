#!/usr/bin/env python3
"""Q4 degradation of the full-depth 84B ambitious export on real text, one GPU, layer by layer.

The export (~232 GB: fp8 experts, an 80 GB Engram table per Engram layer) does not fit one GPU, and the MN5
login nodes kill a process after 300 s of CPU time. So the forward runs layer by layer, for all
quantization variants at once: each layer's weights are loaded once, every variant's copy of the layer is
made by fake-quantizing the base weights (megatron/core/quantization/int4_fake_quant.py: llama.cpp Q4_K /
Q6_K / Q4_0 / Q5_0 / Q8_0 and INT4 RTN, exactly the block structure llama.cpp stores), and each variant's
residual streams (mHC, 4 x 2048 per token) advance through it. A process stops after ~200 s of CPU time
(state saved, exit 75) and the next one resumes (login_q4_eval.sh loops).

The Engram layers read only the table rows the evaluation tokens hash to: ``prep`` reads the 80 GB tables
once sequentially and keeps those rows (a compact table + the remap), resumable in chunks.

    python q4_eval_84b.py prep   --model <export> --work <dir> [--rows-per-domain 6 --seq-len 2048]
    python q4_eval_84b.py run    --model <export> --work <dir>          (repeat until it exits 0)
    python q4_eval_84b.py report --work <dir>

Metrics: per variant the next-token NLL (all / per domain, paired standard error of the difference to the
base over sequences), KL(base || variant) and top-1 agreement with the base; per layer the relative error
of the residual streams against the base (accumulated) and of the layer's mixer output on the base input
(isolated, MoE / CKDA / attention layers).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import resource
import struct
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location(
    "int4_fake_quant", ROOT / "submodules/Megatron-LM/megatron/core/quantization/int4_fake_quant.py"
)
fq = importlib.util.module_from_spec(_spec)
sys.modules["int4_fake_quant"] = fq
_spec.loader.exec_module(fq)

VALID = "/gpfs/projects/ehpc533/users/korbip/data/v8ml-valid"
DOMAINS = ["web_en", "multilingual", "code", "math", "reasoning"]
CPU_BUDGET = float(os.environ.get("Q4_CPU_BUDGET", "200"))
FALLBACK = {"q4_k": "q5_0", "q6_k": "q8_0"}  # llama-quant fallback_type_for (rows not a multiple of 256)


def cpu_used() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


# --------------------------------------------------------------------------- variants

N_FFN_DOWN = 96  # 48 MoE layers x (routed + shared ffn_down) in the GGUF
N_ATTN_V = 6  # attention layers with their own V (kvshare layers have none)


def group_of(name: str, kind: str) -> str | None:
    """The quantization group of an HF tensor (None: llama.cpp keeps it as converted)."""
    if name == "lm_head.weight":
        return "head"
    if name == "model.embed_tokens.weight":
        return "embed"
    if ".mhc." in name or "norm" in name or name.endswith("bias") or "conv1d" in name:
        return None
    if kind == "moe":
        if name.endswith("mixer.gate_up_proj"):
            return "experts_up"
        if name.endswith("mixer.down_proj"):
            return "experts_down"
        if "shared_down_proj" in name:
            return "shared_down"
        if "shared_gate_proj" in name or "shared_up_proj" in name:
            return "shared_up"
        return None  # router gate (ffn_gate_inp), expert bias
    if kind == "attention":
        return "attn_v" if name.endswith("v_proj.weight") else ("attn" if name.endswith("_proj.weight") else None)
    if kind == "kvshare":
        return "attn" if name.endswith("_proj.weight") else None
    if kind == "ckda":
        return "ckda" if re.search(r"mixer\.layer\.(\w+_proj(\.\d)?)\.weight$", name) else None
    if kind == "engram":
        if name.endswith("mixer.table"):
            return "engram_table"
        if re.search(r"(key|value)_proj(_extra\.\d)?\.weight$", name):
            return "engram_proj"
        return None  # gates, sign rows, token map, conv
    return None


def q4_k_m_rule(group: str, layer: int, attn_v_index: int) -> str:
    """llama.cpp Q4_K_M for this model (src/llama-quant.cpp; n_expert = 360 > 1)."""
    if group in ("experts_down", "shared_down"):
        return "q6_k" if fq.llama_use_more_bits(layer, N_FFN_DOWN) else "q4_k"
    if group == "attn_v":
        return "q6_k" if fq.llama_use_more_bits(attn_v_index, N_ATTN_V) else "q4_k"
    if group == "head":
        return "q6_k"
    if group == "engram_table":
        return "q5_0"  # 64-wide rows: Q4_K's fallback
    return "q4_k"


EXPERT_GROUPS = ("experts_up", "experts_down")
DENSE_GROUPS = ("shared_up", "shared_down", "attn", "attn_v", "ckda", "engram_proj", "engram_table", "embed",
                "head")


def _uniform(fmt, groups=EXPERT_GROUPS):
    return {g: fmt for g in groups}


VARIANTS = {
    "base": {},
    "exp_q4_k": _uniform("q4_k"),
    "exp_q4_k_m": {"experts_up": "q4_k", "experts_down": "q4km"},
    "exp_q4_k_m_noq6": {"experts_up": "q4_k", "experts_down": "q4km_skip"},
    "exp_sym128": _uniform("sym128"),
    "exp_asym32": _uniform("asym32"),
    "exp_q4_0": _uniform("q4_0"),
    "exp_q8_0": _uniform("q8_0"),
    "dense_q4_k_m": {g: "q4km" for g in DENSE_GROUPS},
    "full_q4_k_m": {g: "q4km" for g in EXPERT_GROUPS + DENSE_GROUPS},
    "full_q4_k_m_eng8": {**{g: "q4km" for g in EXPERT_GROUPS + DENSE_GROUPS}, "engram_table": "q8_0"},
    "full_q4_k_m_eng4": {**{g: "q4km" for g in EXPERT_GROUPS + DENSE_GROUPS}, "engram_table": "q4_0"},
    "full_q8_0": _uniform("q8_0", EXPERT_GROUPS + DENSE_GROUPS),
    # which dense part carries dense_q4_k_m's gap
    "dense_attn": {"attn": "q4km", "attn_v": "q4km"},
    "dense_ckda": {"ckda": "q4km"},
    "dense_shared": {"shared_up": "q4km", "shared_down": "q4km"},
    "dense_embed_head": {"embed": "q4km", "head": "q4km"},
    "dense_engram": {"engram_proj": "q4km", "engram_table": "q4km"},
    # FP4 serving formats (fp4_serving.md): routed experts only (the vLLM OELLM_MOE_FP4 path), + shared experts
    "exp_nvfp4": _uniform("nvfp4"),
    "exp_nvfp4m": _uniform("nvfp4m"),
    "exp_mxfp4": _uniform("mxfp4"),
    "exp_mxfp4u": _uniform("mxfp4u"),
    "exp_mxfp4m": _uniform("mxfp4m"),
    "exp_shared_nvfp4m": {**_uniform("nvfp4m"), "shared_up": "nvfp4m", "shared_down": "nvfp4m"},
    "dense_nvfp4m": {g: "nvfp4m" for g in ("shared_up", "shared_down", "attn", "attn_v", "ckda")},
    # the proposed release recipe: experts Q4_K_M, every other matrix Q8_0, Engram tables Q5_0
    "rec_exp_q4km_rest_q8": {**{g: "q4km" for g in EXPERT_GROUPS}, **{g: "q8_0" for g in DENSE_GROUPS},
                             "engram_table": "q5_0"},
}
if os.environ.get("Q4_VARIANTS"):  # a subset (base is always kept)
    VARIANTS = {k: v for k, v in VARIANTS.items() if k == "base" or k in os.environ["Q4_VARIANTS"].split(",")}


def format_for(variant: str, name: str, kind: str, layer: int, attn_v_index: int, k: int) -> str | None:
    g = group_of(name, kind)
    if g is None:
        return None
    fmt = VARIANTS[variant].get(g)
    if fmt in ("q4km", "q4km_skip"):
        rule = q4_k_m_rule(g, layer, attn_v_index)
        fmt = None if (fmt == "q4km_skip" and rule == "q6_k") else rule
    if fmt is None:
        return None
    if k % fq.block_size(fmt):
        fmt = FALLBACK.get(fmt)
        if fmt is None or k % fq.block_size(fmt):
            return None
    return fmt


# --------------------------------------------------------------------------- data


class Indexed:
    """A Megatron MMIDIDX dataset without Megatron (one document per item)."""

    DT = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32,
          8: np.uint16}

    def __init__(self, prefix):
        with open(prefix + ".idx", "rb") as f:
            assert f.read(9) == b"MMIDIDX\x00\x00"
            (version,) = np.frombuffer(f.read(8), np.uint64)
            (code,) = np.frombuffer(f.read(1), np.uint8)
            n, _ = np.frombuffer(f.read(16), np.uint64)
            off = f.tell()
        idx = np.memmap(prefix + ".idx", mode="r")
        self.lengths = np.frombuffer(idx, np.int32, int(n), off)
        self.pointers = np.frombuffer(idx, np.int64, int(n), off + self.lengths.nbytes)
        self.dtype = self.DT[int(code)]
        self.bin = np.memmap(prefix + ".bin", mode="r")

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        return np.frombuffer(self.bin, self.dtype, int(self.lengths[i]), int(self.pointers[i]))


def build_tokens(rows_per_domain: int, seq_len: int, bos: int, seed: int = 1234):
    """Rows of seq_len tokens per domain: documents in a seeded order, each with BOS, concatenated."""
    out, dom = [], []
    for d in DOMAINS:
        docs = Indexed(f"{VALID}/{d}_text_document")
        order = np.random.default_rng(seed).permutation(len(docs))
        buf, it = [], iter(order)
        for _ in range(rows_per_domain):
            while len(buf) < seq_len:
                buf.append(bos)
                buf.extend(docs[int(next(it))].tolist())
            out.append(buf[:seq_len])
            dom.append(d)
            buf = []  # each row starts at a document boundary
    return torch.tensor(out, dtype=torch.long), dom


# --------------------------------------------------------------------------- export access


class Export:
    def __init__(self, path: str):
        self.path = Path(path)
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self._headers = {}

    def header(self, file):
        if file not in self._headers:
            with open(self.path / file, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._headers[file] = (json.loads(f.read(n)), 8 + n)
        return self._headers[file]

    def keys(self, prefix):
        return sorted(k for k in self.map if k.startswith(prefix))

    def load(self, keys, device):
        from safetensors import safe_open

        by_file = {}
        for k in keys:
            by_file.setdefault(self.map[k], []).append(k)
        out = {}
        for f, ks in by_file.items():
            with safe_open(str(self.path / f), "pt", device="cpu") as h:
                for k in ks:
                    out[k] = h.get_tensor(k).to(device, non_blocking=False)
        return out

    def raw_info(self, key):
        """(file path, absolute byte offset, dtype, shape) of a tensor."""
        f = self.map[key]
        h, base = self.header(f)
        e = h[key]
        return self.path / f, base + e["data_offsets"][0], e["dtype"], e["shape"]


_VIEW_FILES = [
    "oellm_ambitious/configuration_oellm_ambitious.py", "oellm_ambitious/modeling_oellm_ambitious.py",
    "oellm_ambitious/mhc_kernels.py", "oellm_ambitious/oellm_kernels.py", "oellm_ambitious/sparse_attention.py",
    "oellm_ambitious/page_sparse.py", "oellm_ambitious/sparse_variants.py",
    "oellm_hybrid/configuration_oellm_hybrid.py", "oellm_hybrid/modeling_oellm_hybrid.py",
]


def hf_classes():
    """The export's remote code as one package (the layout an export directory has), from this checkout."""
    import shutil
    import tempfile

    view = Path(tempfile.mkdtemp(prefix="q4view_")) / "oellm_q4view"
    view.mkdir()
    (view / "__init__.py").write_text("")
    for f in _VIEW_FILES:
        shutil.copy(ROOT / "oellm_autoexp/hf_export" / f, view / Path(f).name)
    sys.path.insert(0, str(view.parent))
    from oellm_q4view import modeling_oellm_ambitious as M
    from oellm_q4view.configuration_oellm_ambitious import OellmAmbitiousConfig

    return M, OellmAmbitiousConfig


# --------------------------------------------------------------------------- prep


def engram_layers(cfg):
    return [i for i, t in enumerate(cfg["block_types"]) if t == "engram"]


def cmd_prep(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    ex = Export(a.model)
    tok_file = work / "tokens.pt"
    if not tok_file.exists():
        tokens, dom = build_tokens(a.rows_per_domain, a.seq_len, int(ex.cfg.get("bos_token_id", 1)))
        torch.save({"tokens": tokens, "domains": dom}, tok_file)
        print(f"tokens {tuple(tokens.shape)}", flush=True)
    tokens = torch.load(tok_file)["tokens"]
    M, Cfg = hf_classes()
    cfg = Cfg.from_pretrained(a.model)
    for li in engram_layers(ex.cfg):
        out = work / f"engram{li}_rows.npy"
        if out.exists():
            continue
        uniq_file = work / f"engram{li}_unique.npy"
        if not uniq_file.exists():
            with torch.device("meta"):
                eng = M.OellmEngramV2(cfg, li)
            tm = ex.load([f"model.layers.{li}.mixer.token_map"], "cpu")[f"model.layers.{li}.mixer.token_map"]
            ids = tm[tokens]
            p = max(eng.orders) - 1
            shifted = torch.cat([torch.zeros(ids.shape[0], p, dtype=torch.long), ids.long() + 1], 1)
            rows = eng._rows(shifted, tokens.shape[1])
            np.save(uniq_file, torch.unique(rows).numpy())
        uniq = np.load(uniq_file)
        path, off, dtype, shape = ex.raw_info(f"model.layers.{li}.mixer.table")
        assert dtype == "BF16" and shape[1] == 64, (dtype, shape)
        row_bytes = 128
        chunk_rows = 1 << 23  # 1 GiB
        prog = work / f"engram{li}_progress.npz"
        got = np.zeros((len(uniq), 64), dtype=np.uint16)
        start = 0
        if prog.exists():
            z = np.load(prog)
            got, start = z["got"], int(z["next"])
        buf = np.empty(chunk_rows * 64, dtype=np.uint16)
        t0 = time.time()
        with open(path, "rb", buffering=0) as f:
            while start < shape[0]:
                n = min(chunk_rows, shape[0] - start)
                f.seek(off + start * row_bytes)
                view = memoryview(buf)[: n * 64].cast("B")
                got_bytes = 0
                while got_bytes < n * row_bytes:
                    got_bytes += f.readinto(view[got_bytes:])
                lo, hi = np.searchsorted(uniq, [start, start + n])
                got[lo:hi] = buf[: n * 64].reshape(n, 64)[uniq[lo:hi] - start]
                start += n
                if cpu_used() > CPU_BUDGET:
                    np.savez(prog, got=got, next=start)
                    print(f"engram {li}: {start}/{shape[0]} rows read, CPU budget -> resume", flush=True)
                    return 75
        np.save(out, got)
        prog.unlink(missing_ok=True)
        print(f"engram {li}: {len(uniq)} rows kept ({time.time() - t0:.0f} s)", flush=True)
    print("prep done", flush=True)
    return 0


# --------------------------------------------------------------------------- run


def quant(t: torch.Tensor, fmt: str) -> torch.Tensor:
    """A fake-quantized copy (Triton for Q4_K on the GPU, the torch references otherwise)."""
    if fmt == "q4_k" and t.is_cuda and fq.HAVE_TRITON:
        out = t.contiguous().clone()
        return fq.fake_quant_(out, "q4_k")
    return fq.fake_quant(t, fmt)


def _owner(module, dotted):
    parts = dotted.split(".")
    for p in parts[:-1]:
        module = getattr(module, p)
    return module, parts[-1]


def set_tensor(module, dotted, t):
    owner, attr = _owner(module, dotted)
    if attr in owner._parameters:
        owner._parameters[attr] = torch.nn.Parameter(t, requires_grad=False)
    else:
        owner._buffers[attr] = t


def clear_caches(module):
    for m in module.modules():
        for k in ("_qgkv", "_gate_f32", "_shared_gu", "_kv"):
            m.__dict__.pop(k, None)


def build_layer(M, cfg, ex: Export, li: int, work: Path, dev):
    kind = cfg.block_types[li]
    with torch.device("meta"):
        layer = M.OellmAmbitiousLayer(cfg, li)
    prefix = f"model.layers.{li}."
    keys = [k for k in ex.keys(prefix) if not k.endswith("mixer.table")]
    sd = ex.load(keys, dev)
    local = {k[len(prefix):]: v for k, v in sd.items()}
    if kind == "engram":
        rows = torch.from_numpy(np.load(work / f"engram{li}_rows.npy").view(np.int16)).view(torch.bfloat16)
        local["mixer.table"] = rows.to(dev)
    if kind == "engram":  # the compact table replaces the full one
        layer.mixer.table = torch.nn.Parameter(torch.empty(local["mixer.table"].shape, device="meta"),
                                               requires_grad=False)
    missing, unexpected = layer.load_state_dict(local, strict=False, assign=True)
    assert not unexpected, unexpected
    left = [n for n, t in list(layer.named_parameters()) + list(layer.named_buffers()) if t.is_meta]
    assert not left, f"layer {li}: tensors not in the export: {left}"
    layer.requires_grad_(False)
    if kind == "moe" and layer.mixer.fp8:
        layer.mixer.prepare_grouped_experts()  # bf16 experts = the fp8 dequantization (Megatron rounding)
    if kind == "engram":
        uniq = torch.from_numpy(np.load(work / f"engram{li}_unique.npy")).to(dev)
        orig = layer.mixer._rows

        def _rows(self, shifted, s, _orig=orig, _u=uniq):
            r = _orig(shifted.to(_u.device), s)
            return torch.searchsorted(_u, r)

        layer.mixer._rows = types.MethodType(_rows, layer.mixer)
    return layer, kind


def quant_names(layer, kind, li):
    """(dotted name, full HF name, tensor) of the layer's tensors some variant quantizes."""
    out = []
    for n, t in list(layer.named_parameters()) + list(layer.named_buffers()):
        full = f"model.layers.{li}.{n}"
        if t.dim() >= 2 and t.is_floating_point() and group_of(full, kind) is not None:
            out.append((n, full, t))
    return out


@torch.no_grad()
def cmd_run(a):
    work = Path(a.work)
    dev = torch.device("cuda")
    ex = Export(a.model)
    M, Cfg = hf_classes()
    cfg = Cfg.from_pretrained(a.model)
    data = torch.load(work / "tokens.pt")
    tokens = data["tokens"].to(dev)
    n_rows, s = tokens.shape
    mb = a.micro_batch
    variants = list(VARIANTS)
    state_file = work / "state.pt"
    metrics_file = work / "layers.jsonl"
    attn_layers = [i for i, t in enumerate(cfg.block_types) if t == "attention"]
    src_of = {int(k): int(v) for k, v in (cfg.kv_share_sources or {}).items()}
    sources = set(src_of.values())

    if state_file.exists():
        st = torch.load(state_file, map_location="cpu")
        nxt, streams, kv = st["next"], {v: t.to(dev) for v, t in st["streams"].items()}, st["kv"]
        kv = {v: [tuple(x.to(dev) for x in mbkv) for mbkv in lst] for v, lst in kv.items()} if kv else {}
        print(f"resume at layer {nxt}", flush=True)
    else:
        nxt, kv = 0, {}
        emb = ex.load(["model.embed_tokens.weight"], dev)["model.embed_tokens.weight"]
        streams = {}
        for v in variants:
            fmt = format_for(v, "model.embed_tokens.weight", "", -1, -1, emb.shape[1])
            w = quant(emb, fmt) if fmt else emb
            x = torch.nn.functional.embedding(tokens, w)
            streams[v] = x.unsqueeze(-2).expand(n_rows, s, cfg.mhc_expansion_rate, x.shape[-1]).contiguous()
            del w
        del emb
        metrics_file.unlink(missing_ok=True)

    n_layers = cfg.num_hidden_layers
    stop = int(os.environ.get("Q4_MAX_LAYERS", n_layers))  # smoke tests: stop after this many layers
    while nxt < n_layers:
        if nxt >= stop:
            print(f"Q4_MAX_LAYERS={stop}: stopping (no state saved)", flush=True)
            return 0
        li = nxt
        t0 = time.time()
        layer, kind = build_layer(M, cfg, ex, li, work, dev)
        if li in sources:
            layer.mixer.keep_kv = True
        attn_v_index = attn_layers.index(li) if li in attn_layers else -1
        qn = quant_names(layer, kind, li)
        base_w = {n: t for n, _, t in qn}
        rec = {"layer": li, "kind": kind, "stream_rel": {}, "mixer_rel": {}}
        probe_in = {}
        new_kv = {}
        for v in variants:
            fmts = {}
            for n, full, t in qn:
                fmt = format_for(v, full, kind, li, attn_v_index, t.shape[-1])
                fmts[n] = fmt
                set_tensor(layer, n, quant(base_w[n], fmt) if fmt else base_w[n])
            clear_caches(layer)
            if v == "base":
                rec["formats"] = {n: f for n, f in fmts.items()}
            outs, kvs = [], []
            for r0 in range(0, n_rows, mb):
                sl = slice(r0, r0 + mb)
                ids = tokens[sl]
                if li in src_of:
                    layer.mixer.kv = kv[v][r0 // mb]
                if v == "base" and r0 == 0 and kind in ("moe", "ckda", "attention"):
                    h = layer.mixer.register_forward_hook(
                        lambda m, inp, out: probe_in.__setitem__("x", inp[0].detach()))
                    o, _ = layer(streams[v][sl], None, ids, None, None, False)
                    h.remove()
                else:
                    o, _ = layer(streams[v][sl], None, ids, None, None, False)
                outs.append(o)
                if li in sources:
                    kvs.append(tuple(t.detach() for t in layer.mixer.last_kv))
                    layer.mixer.last_kv = None
                if li in src_of:
                    layer.mixer.kv = None
            streams[v] = torch.cat(outs)
            del outs
            if li in sources:
                new_kv[v] = kvs
            # isolated error of the mixer on the base input (first micro-batch)
            if "x" in probe_in and v != "base" and any(fmts.values()):
                xin = probe_in["x"]
                y = layer._mix(xin, None, tokens[:mb], None, None, False)[0]
                probe_in.setdefault("y_" + v, y)
            elif "x" in probe_in and v == "base":
                probe_in["y_base"] = layer._mix(probe_in["x"], None, tokens[:mb], None, None, False)[0]
        for v in variants:
            if v != "base":
                d = (streams[v].float() - streams["base"].float()).norm() / streams["base"].float().norm()
                rec["stream_rel"][v] = float(d)
                yv = probe_in.get("y_" + v)
                if yv is not None:
                    yb = probe_in["y_base"].float()
                    rec["mixer_rel"][v] = float((yv.float() - yb).norm() / yb.norm())
        if li in sources:
            kv = new_kv
        elif li in src_of:
            kv = {}
        del layer, base_w, probe_in
        torch.cuda.empty_cache()
        rec["seconds"] = round(time.time() - t0, 1)
        rec["cpu"] = round(cpu_used(), 1)
        with open(metrics_file, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"layer {li} {kind}: {rec['seconds']} s, cpu {rec['cpu']} s, stream_rel full_q4_k_m "
              f"{rec['stream_rel'].get('full_q4_k_m', 0):.4f} exp_q4_k_m {rec['stream_rel'].get('exp_q4_k_m', 0):.4f}",
              flush=True)
        nxt = li + 1
        if cpu_used() > CPU_BUDGET:
            tmp = work / "state.tmp"
            torch.save({"next": nxt, "streams": {v: t.cpu() for v, t in streams.items()},
                        "kv": {v: [tuple(x.cpu() for x in m) for m in lst] for v, lst in kv.items()}}, tmp)
            os.replace(tmp, state_file)
            print(f"CPU budget: state saved at layer {nxt}", flush=True)
            return 75

    # head: NLL, KL to the base, top-1 agreement
    sd = ex.load(["model.norm.weight", "lm_head.weight"], dev)
    norm = M.OellmRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.layernorm_zero_centered_gamma).to(dev)
    norm.weight.data.copy_(sd["model.norm.weight"])
    head = sd["lm_head.weight"]
    heads = {}
    res = {v: {"nll": torch.zeros(n_rows, s - 1, device=dev), "kl": torch.zeros(n_rows, s - 1, device=dev),
               "top1": torch.zeros(n_rows, s - 1, device=dev)} for v in variants}
    labels = tokens[:, 1:]
    for r in range(n_rows):
        base_lp = None
        for v in variants:
            fmt = format_for(v, "lm_head.weight", "", -1, -1, head.shape[1])
            if fmt not in heads:
                heads[fmt] = quant(head, fmt) if fmt else head
            h = norm(streams[v][r, :-1].mean(dim=-2))
            for c0 in range(0, s - 1, 512):
                hc = h[c0 : c0 + 512]
                lp = torch.log_softmax(torch.nn.functional.linear(hc, heads[fmt]).float(), -1)
                lab = labels[r, c0 : c0 + 512]
                res[v]["nll"][r, c0 : c0 + 512] = -lp.gather(-1, lab[:, None]).squeeze(-1)
                if v == "base":
                    base_lp = base_lp if base_lp is not None else {}
                    base_lp[c0] = lp
                else:
                    bl = base_lp[c0]
                    res[v]["kl"][r, c0 : c0 + 512] = (bl.exp() * (bl - lp)).sum(-1)
                    res[v]["top1"][r, c0 : c0 + 512] = (bl.argmax(-1) == lp.argmax(-1)).float()
        if cpu_used() > CPU_BUDGET + 60:
            print("warning: CPU budget exceeded in the head", flush=True)
    out = {v: {k: t.cpu() for k, t in d.items()} for v, d in res.items()}
    torch.save({"per_token": out, "domains": data["domains"]}, work / "final.pt")
    state_file.unlink(missing_ok=True)
    print("run done", flush=True)
    return 0


def cmd_report(a):
    work = Path(a.work)
    z = torch.load(work / "final.pt")
    pt, doms = z["per_token"], z["domains"]
    base = pt["base"]["nll"].double()
    rows = []
    for v, d in pt.items():
        nll = d["nll"].double()
        diff = (nll - base).mean(1)  # per sequence
        se = float(diff.std() / max(1, len(diff) - 1) ** 0.5) if v != "base" else 0.0
        r = {"variant": v, "nll": float(nll.mean()), "d_nll": float(diff.mean()), "se": se,
             "kl": float(d["kl"].double().mean()), "top1": float(d["top1"].double().mean()) if v != "base" else 1.0}
        for dom in sorted(set(doms)):
            idx = [i for i, x in enumerate(doms) if x == dom]
            r[f"d_{dom}"] = float((nll[idx] - base[idx]).mean())
        rows.append(r)
    lines = ["| variant | NLL | ΔNLL (± se) | KL(base‖v) | top-1 = base | " + " | ".join(
        f"Δ {d}" for d in sorted(set(doms))) + " |", "|---" * (5 + len(set(doms))) + "|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['nll']:.4f} | {r['d_nll']:+.4f} ± {r['se']:.4f} | {r['kl']:.4f} | "
                     f"{100 * r['top1']:.1f} % | " + " | ".join(f"{r['d_' + d]:+.4f}" for d in sorted(set(doms))) + " |")
    print("\n".join(lines))
    layers = [json.loads(x) for x in open(work / "layers.jsonl")]
    print("\nper-layer isolated mixer error (mean over layers of a kind):")
    kinds = sorted({x["kind"] for x in layers})
    for v in VARIANTS:
        if v == "base":
            continue
        parts = []
        for k in kinds:
            vals = [x["mixer_rel"][v] for x in layers if x["kind"] == k and v in x["mixer_rel"]]
            if vals:
                parts.append(f"{k} {np.mean(vals):.4f}")
        last = layers[-1]["stream_rel"].get(v, float("nan"))
        print(f"  {v}: {', '.join(parts)}; final stream rel {last:.4f}")
    (work / "report.json").write_text(json.dumps({"variants": rows, "layers": layers}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "report"])
    ap.add_argument("--model")
    ap.add_argument("--work", required=True)
    ap.add_argument("--rows-per-domain", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=6)
    a = ap.parse_args()
    return {"prep": cmd_prep, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
