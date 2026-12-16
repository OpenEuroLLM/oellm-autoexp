#!/usr/bin/env python3
"""Train a DSpark drafter (dspark_model.py) for the oellm_ambitious target, online against the frozen target.

The target's hidden states are never stored: a vLLM server of the target (the fork, ``extract_hidden_states``
speculative method + ``ExampleHiddenStatesConnector`` writing to a node-local /dev/shm directory) prefills each
training sequence (``max_tokens 1``), the trainer reads the per-request safetensors file ([S, n_layers, h]) and
deletes it at once. The training data are token ids only: the target's own generations of chat / RL-pool prompts
(drafter_gen.py). One feature request per sequence costs one prefill, ~10x cheaper per token than generating it.

    # typed config (config/posttrain/drafter/*.yaml: arch / loss / train / data / target), one process per GPU
    torchrun --nproc-per-node 4 dspark_train.py --config dspark_v1.yaml --out OUT [--set train.steps=100 ...]

``data.source``:
  server  the vLLM extract_hidden_states server at ``data.server_url`` (aux ids = target_layer_ids + 1, and the
          final layer's output (id = number of layers) for the soft labels)
  files   dflash_train.py feature shards (``feats_*.pt``: tokens / feats / prompt_len; hard labels only) -- tests

Resumable: ``<out>/train_state.pt`` (model, optimizer, step, data cursor). Writes the servable checkpoint
``<out>/dspark_<tag>/`` (config.json + model.safetensors) at every save and at the end, and one JSON line per log
interval to ``<out>/train_log.jsonl``. Stops at ``train.steps``, after ``train.minutes``, or on SIGTERM / SIGUSR1
(with a final save).
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import glob
import gzip
import json
import math
import os
import queue
import random
import signal
import sys
import threading
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dspark_model import DraftArch, DSparkDrafter, LossCfg, drafter_loss, make_batch  # noqa: E402

STOP = threading.Event()


# ------------------------------------------------------------------------------------------------ typed config
@dataclass
class TrainCfg:
    steps: int = 20000
    minutes: float = 0.0            # 0 = no time limit
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup: int = 200
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    batch_seqs: int = 2             # sequences per rank and step
    anchors: int = 256              # anchors per sequence (fewer if the generation is shorter)
    block_min: int = 3              # block length per anchor ~ U[block_min, block_size] (serve any k in between)
    max_seq_len: int = 6144         # crop window per sequence (features come from the full sequence)
    log_every: int = 20
    save_every: int = 1000
    eval_seqs: int = 32             # held-out sequences for the teacher-forced estimate at every save
    seed: int = 0
    dtype: str = "bfloat16"


@dataclass
class DataCfg:
    source: str = "server"          # server | files
    sequences: list[str] = field(default_factory=list)   # drafter_gen.py jsonl (globs; .gz ok) or gen.json lists
    files_dir: str = ""             # source files: dflash_train.py feature shards
    server_url: str = "http://127.0.0.1:8300"
    served_model: str = "policy"
    inflight: int = 8               # feature requests in flight per rank
    queue_size: int = 16            # loaded sequences waiting per rank
    heldout_frac: float = 0.01
    min_gen_tokens: int = 16
    draft_vocab_file: str = ""      # json list of target ids; built from the training generations if missing
    keep_ids: list[int] = field(default_factory=lambda: list(range(0, 113)))   # specials / control tokens


@dataclass
class TargetCfg:
    model: str = ""                 # the HF export (embedding, final norm, lm_head, config)
    num_layers: int = 0             # 0 = from the export's config (len(block_types))


@dataclass
class Config:
    arch: DraftArch = field(default_factory=DraftArch)
    loss: LossCfg = field(default_factory=LossCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    data: DataCfg = field(default_factory=DataCfg)
    target: TargetCfg = field(default_factory=TargetCfg)


def _coerce(cls, d: dict):
    """dict -> dataclass, recursively, rejecting unknown keys (a typo must not pass silently)."""
    names = {f.name: f for f in dataclasses.fields(cls)}
    bad = set(d) - set(names)
    if bad:
        raise SystemExit(f"{cls.__name__}: unknown keys {sorted(bad)}")
    kw = {}
    for k, v in d.items():
        t = names[k].type
        sub = {"DraftArch": DraftArch, "LossCfg": LossCfg, "TrainCfg": TrainCfg, "DataCfg": DataCfg,
               "TargetCfg": TargetCfg}.get(t if isinstance(t, str) else getattr(t, "__name__", ""))
        kw[k] = _coerce(sub, v) if sub is not None and isinstance(v, dict) else v
    return cls(**kw)


OTHER_SECTIONS = ("gen", "serve", "eval", "tiny")  # read by drafter_gen.py / drafter_run.py


def load_config(path: str | None, overrides: list[str]) -> Config:
    import yaml

    d = yaml.safe_load(open(path)) if path else {}
    d = {k: v for k, v in (d or {}).items() if k not in OTHER_SECTIONS}
    for ov in overrides:  # section.key=value (yaml-parsed value)
        k, v = ov.split("=", 1)
        sec, key = k.split(".", 1)
        d.setdefault(sec, {})[key] = yaml.safe_load(v)
    return _coerce(Config, d)


# ------------------------------------------------------------------------------------------------ data
def read_sequences(patterns: list[str], min_gen: int) -> list[dict]:
    """drafter_gen.py records {"id", "prompt_ids", "gen_ids", ...} or dflash_train.py gen.json lists."""
    out = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            op = gzip.open if path.endswith(".gz") else open
            with op(path, "rt") as f:
                if path.endswith(".json"):
                    rows = json.load(f)
                    for i, r in enumerate(rows):
                        out.append({"id": f"{os.path.basename(path)}:{i}", "prompt_ids": r["prompt"],
                                    "gen_ids": r["gen"]})
                    continue
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        if r.get("gen_ids") is not None:
                            out.append(r)
    return [r for r in out if len(r["gen_ids"]) >= min_gen]


def split_heldout(seqs: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Deterministic by id (so a resumed / re-run job holds out the same sequences)."""
    import hashlib

    def h(r):  # a key of its own: drafter_gen.py already keeps the prompts with hash(id) < heldout_frac out
        return int(hashlib.sha1(f"{r['id']}:drafter_valid".encode()).hexdigest()[:8], 16) / 2 ** 32

    held = [r for r in seqs if h(r) < frac]
    return [r for r in seqs if h(r) >= frac], held


def build_draft_vocab(seqs: list[dict], size: int, vocab: int, keep: list[int]) -> tuple[list[int], float]:
    """The `size` most frequent target ids of the generations (+ the keep ids), ascending; and their coverage."""
    cnt: Counter = Counter()
    for r in seqs:
        cnt.update(r["gen_ids"])
    total = sum(cnt.values())
    ids = set(i for i in keep if i < vocab)
    for t, _ in cnt.most_common():
        if len(ids) >= size:
            break
        ids.add(int(t))
    for t in range(vocab):  # pad with low ids (rare tokens) if the data are small
        if len(ids) >= size:
            break
        ids.add(t)
    cov = sum(cnt[t] for t in ids) / max(1, total)
    return sorted(ids), cov


def target_tensor(model: str, name: str) -> torch.Tensor:
    from safetensors import safe_open

    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(model, idx[name]), "pt") as f:
        return f.get_tensor(name)


def target_num_layers(model: str) -> int:
    c = json.load(open(os.path.join(model, "config.json")))
    return int(c.get("num_hidden_layers") or len(c["block_types"]))


class ServerFeatures:
    """Feature requests to the extract_hidden_states server, `inflight` at a time, results in a bounded queue."""

    def __init__(self, cfg: Config, n_layers: int, seqs: list[dict], order_fn, max_len: int):
        self.cfg, self.seqs, self.order_fn = cfg, seqs, order_fn
        a = cfg.arch
        self.aux_ids = sorted(set([j + 1 for j in a.target_layer_ids] + [n_layers]))
        self.feat_idx = [self.aux_ids.index(j + 1) for j in a.target_layer_ids]
        self.final_idx = self.aux_ids.index(n_layers)
        self.q: queue.Queue = queue.Queue(maxsize=cfg.data.queue_size)
        self.max_len = max_len
        self.lat: list[float] = []
        self.err = 0
        self.threads = [threading.Thread(target=self._worker, daemon=True) for _ in range(cfg.data.inflight)]
        self.lock = threading.Lock()
        for t in self.threads:
            t.start()

    def _request(self, toks: list[int]) -> dict:
        body = {"model": self.cfg.data.served_model, "prompt": toks, "max_tokens": 1, "temperature": 0.0}
        req = urllib.request.Request(self.cfg.data.server_url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.loads(r.read())

    def fetch(self, r: dict) -> dict | None:
        toks = list(r["prompt_ids"]) + list(r["gen_ids"])
        t0 = time.time()
        resp = self._request(toks)
        path = ((resp.get("kv_transfer_params") or {}).get("hidden_states_path")
                or ((resp.get("choices") or [{}])[0].get("kv_transfer_params") or {}).get("hidden_states_path"))
        if not path:
            raise RuntimeError(f"no hidden_states_path in the response: {str(resp)[:300]}")
        from safetensors.torch import load_file

        lock = path + ".lock"
        try:
            with open(lock) as lf:
                fcntl.flock(lf, fcntl.LOCK_SH)
                data = load_file(path, device="cpu")
        finally:
            for p in (path, lock):
                try:
                    os.remove(p)
                except OSError:
                    pass
        hs = data["hidden_states"]  # [S, n_aux_ids, h]
        tid = data.get("token_ids")
        if hs.shape[0] != len(toks) or (tid is not None and tid.numel() == len(toks) and
                                         not torch.equal(tid.long(), torch.tensor(toks))):
            raise RuntimeError(f"feature / token mismatch: {tuple(hs.shape)} vs {len(toks)} tokens")
        self.lat.append(time.time() - t0)
        feats = hs[:, self.feat_idx].reshape(hs.shape[0], -1).to(torch.bfloat16)
        final = hs[:, self.final_idx].to(torch.bfloat16)
        return crop({"tokens": torch.tensor(toks), "feats": feats, "final": final,
                     "prompt_len": len(r["prompt_ids"])}, self.max_len, self.cfg.arch.swa_window)

    def _worker(self) -> None:
        while not STOP.is_set():
            with self.lock:
                i = self.order_fn()
            if i is None:
                return
            try:
                item = self.fetch(self.seqs[i])
            except Exception as e:  # noqa: BLE001 -- a failed request skips the sequence, counted
                self.err += 1
                print(f"[dspark] feature request failed ({self.err}): {e}", flush=True)
                if self.err > 50 and self.err > 0.2 * (len(self.lat) + 1):
                    STOP.set()
                time.sleep(1)
                continue
            while not STOP.is_set():
                try:
                    self.q.put(item, timeout=5)
                    break
                except queue.Full:
                    pass

    def get(self) -> dict:
        while True:  # keeps waiting after a stop signal: the loop leaves at the next step boundary (all ranks)
            try:
                return self.q.get(timeout=5)
            except queue.Empty:
                if STOP.is_set() and not any(t.is_alive() for t in self.threads):
                    raise SystemExit(0)


def crop(s: dict, max_len: int, window: int) -> dict:
    """A random window of at most max_len tokens that keeps anchors only where their whole (sliding-window)
    context lies inside the crop: prompt_len is moved to the first usable anchor + 1."""
    n = len(s["tokens"])
    if n <= max_len:
        return s
    lo = random.randint(max(0, s["prompt_len"] - window - 1), n - max_len) if n - max_len > 0 else 0
    lo = min(lo, n - max_len)
    out = {k: (v[lo:lo + max_len] if torch.is_tensor(v) else v) for k, v in s.items()}
    first_anchor = s["prompt_len"] - 1 - lo
    if lo > 0:
        first_anchor = max(first_anchor, window if window > 0 else max_len)  # full attention: no crop context
    out["prompt_len"] = max(1, first_anchor + 1)
    return out


class FileFeatures:
    def __init__(self, cfg: Config, rank: int, world: int):
        shards = sorted(glob.glob(os.path.join(cfg.data.files_dir, "feats_*.pt")))
        self.items = [s for f in shards for s in torch.load(f)]
        for s in self.items:
            s["tokens"] = s["tokens"].long()
            s.setdefault("final", None)
        self.items = self.items[rank::world]
        self.lat, self.err = [], 0
        self.rng = random.Random(cfg.train.seed + rank)

    def get(self) -> dict:
        return self.rng.choice(self.items)


def allreduce_grads(model: torch.nn.Module, world: int, bucket: int = 64 << 20) -> None:
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    i = 0
    while i < len(grads):
        j, n = i, 0
        while j < len(grads) and (n == 0 or n + grads[j].numel() <= bucket):
            n += grads[j].numel()
            j += 1
        flat = torch.cat([g.reshape(-1).float() for g in grads[i:j]])
        torch.distributed.all_reduce(flat)
        flat.div_(world)
        o = 0
        for g in grads[i:j]:
            g.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()
        i = j


# ------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="section.key=value overrides")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    a = ap.parse_args(argv)
    cfg = load_config(a.config or None, a.set)
    if a.dry_run:
        print(json.dumps(dataclasses.asdict(cfg), indent=1))
        return 0
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(s, lambda *_: STOP.set())

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    dev = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    if world > 1:
        torch.distributed.init_process_group("nccl" if dev.type == "cuda" else "gloo")
    os.makedirs(a.out, exist_ok=True)
    tr, A = cfg.train, cfg.arch
    random.seed(tr.seed + rank)
    torch.manual_seed(tr.seed)
    dtype = getattr(torch, tr.dtype)

    n_layers = cfg.target.num_layers or target_num_layers(cfg.target.model)
    tcfg = json.load(open(os.path.join(cfg.target.model, "config.json")))
    if A.hidden_size != tcfg["hidden_size"] or A.target_hidden_size != tcfg["hidden_size"]:
        raise SystemExit(f"arch hidden sizes must equal the target's ({tcfg['hidden_size']})")
    if max(A.target_layer_ids) >= n_layers:
        raise SystemExit(f"target_layer_ids {A.target_layer_ids} beyond the target's {n_layers} layers")
    A.vocab_size = int(tcfg["vocab_size"])

    # ---- data
    seqs, held = [], []
    if cfg.data.source == "server":
        seqs = read_sequences(cfg.data.sequences, cfg.data.min_gen_tokens)
        seqs, held = split_heldout(seqs, cfg.data.heldout_frac, tr.seed)
        if rank == 0:
            print(f"[dspark] {len(seqs)} training / {len(held)} held-out sequences, "
                  f"{sum(len(r['gen_ids']) for r in seqs) / 1e6:.2f}M generated tokens", flush=True)
    vocab_file = cfg.data.draft_vocab_file or os.path.join(a.out, "draft_vocab.json")
    if 0 < A.draft_vocab_size < A.vocab_size:
        if os.path.exists(vocab_file):
            draft_ids = json.load(open(vocab_file))["ids"]
        else:
            if not seqs:
                raise SystemExit("a reduced draft vocabulary needs data.sequences (or data.draft_vocab_file)")
            draft_ids, cov = build_draft_vocab(seqs, A.draft_vocab_size, A.vocab_size, cfg.data.keep_ids)
            if rank == 0:
                json.dump({"ids": draft_ids, "coverage": cov}, open(vocab_file + ".tmp", "w"))
                os.replace(vocab_file + ".tmp", vocab_file)
                print(f"[dspark] draft vocabulary {len(draft_ids)}: coverage of the generations {cov:.4f}",
                      flush=True)
        draft_ids_t = torch.tensor(draft_ids, dtype=torch.long)
    else:
        A.draft_vocab_size = 0
        draft_ids_t = None

    # ---- target tensors (frozen) and the drafter
    embed = target_tensor(cfg.target.model, "model.embed_tokens.weight").to(dev, dtype)
    head_name = "model.embed_tokens.weight" if tcfg.get("tie_word_embeddings") else "lm_head.weight"
    t_head = target_tensor(cfg.target.model, head_name).to(dev, dtype)
    target = {"norm": target_tensor(cfg.target.model, "model.norm.weight").to(dev, torch.float32),
              "head": t_head, "eps": float(tcfg.get("rms_norm_eps", 1e-5))}
    model = DSparkDrafter(A).to(dev)
    model.init_from_target(t_head, draft_ids_t)
    n_par = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(f"[dspark] drafter {n_par / 1e6:.1f}M parameters; arch {json.dumps(dataclasses.asdict(A))}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "markov_w1" not in n]
    nodecay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "markov_w1" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tr.weight_decay},
                             {"params": nodecay, "weight_decay": 0.0}], lr=tr.lr, betas=(0.9, 0.95), eps=1e-8)
    state_path = os.path.join(a.out, "train_state.pt")
    step, cursor, epoch = 0, 0, 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, cursor, epoch = st["step"], st.get("cursor", 0), st.get("epoch", 0)
        if rank == 0:
            print(f"[dspark] resumed at step {step} (epoch {epoch}, cursor {cursor})", flush=True)

    # ---- feature sources (each rank: its own requests; a shared epoch order, rank-strided)
    order_state = {"epoch": epoch, "cursor": cursor + rank, "perm": None}

    def next_index():
        n = len(seqs)
        if n == 0:
            return None
        if order_state["perm"] is None or order_state["cursor"] >= n:
            if order_state["perm"] is not None:
                order_state["epoch"] += 1
                order_state["cursor"] = rank
                # the generation run may still be appending: pick up the new sequences at every epoch
                fresh, _ = split_heldout(read_sequences(cfg.data.sequences, cfg.data.min_gen_tokens),
                                         cfg.data.heldout_frac, tr.seed)
                known = {r["id"] for r in seqs}
                seqs.extend(r for r in fresh if r["id"] not in known)
                n = len(seqs)
                if rank == 0:
                    print(f"[dspark] epoch {order_state['epoch']}: {n} training sequences", flush=True)
            g = torch.Generator().manual_seed(tr.seed * 1000 + order_state["epoch"])
            order_state["perm"] = torch.randperm(n, generator=g).tolist()
        i = order_state["perm"][order_state["cursor"]]
        order_state["cursor"] += world
        return i

    if cfg.data.source == "server":
        src = ServerFeatures(cfg, n_layers, seqs, next_index, tr.max_seq_len)
    elif cfg.data.source == "files":
        src = FileFeatures(cfg, rank, world)
        target = None
    else:
        raise SystemExit(f"unknown data.source {cfg.data.source!r}")

    def lr_at(s: int) -> float:
        w = min(1.0, (s + 1) / max(1, tr.warmup))
        prog = min(1.0, s / max(1, tr.steps))
        return tr.lr * w * (tr.min_lr_ratio + (1 - tr.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))

    def save(tag: str) -> None:
        if rank != 0:
            return
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                    "cursor": max(0, order_state["cursor"] - rank - world * (cfg.data.queue_size + cfg.data.inflight)),
                    "epoch": order_state["epoch"], "config": dataclasses.asdict(cfg)}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        model.save_vllm(os.path.join(a.out, f"dspark_{tag}"), {"step": step, "target": cfg.target.model})
        print(f"[dspark] saved step {step} -> {a.out}/dspark_{tag}", flush=True)

    @torch.no_grad()
    def evaluate() -> dict | None:
        if cfg.data.source != "server" or not held or rank != 0:
            return None
        model.eval()
        g = torch.Generator().manual_seed(7)
        agg: dict = {}
        n = 0
        for r in held[: tr.eval_seqs]:
            try:
                s = src.fetch(r)
            except Exception as e:  # noqa: BLE001
                print(f"[dspark] eval fetch failed: {e}", flush=True)
                continue
            bt = {k: v.to(dev) for k, v in make_batch([s], A, tr.anchors, g, A.block_size).items()}
            with torch.enable_grad():
                _, st = drafter_loss(model, bt, embed, target, cfg.loss, dtype)
            model.zero_grad(set_to_none=True)
            if not st.get("rows"):
                continue
            n += 1
            for k in ("soft", "hard", "al_est"):
                agg[k] = agg.get(k, 0.0) + st[k]
            for k in ("top1", "accept"):
                agg[k] = [x + y for x, y in zip(agg.get(k, [0.0] * len(st[k])), st[k])]
        model.train()
        if not n:
            return None
        return {k: (v / n if not isinstance(v, list) else [round(x / n, 4) for x in v]) for k, v in agg.items()} | {
            "seqs": n}

    t_end = time.time() + tr.minutes * 60 if tr.minutes > 0 else float("inf")
    log = open(os.path.join(a.out, "train_log.jsonl"), "a") if rank == 0 else None
    gen = torch.Generator().manual_seed(tr.seed * 7919 + rank + step)
    t0, toks_seen, last_save = time.time(), 0, step
    model.train()
    def should_stop() -> bool:
        """The same decision on every rank (a rank that leaves the loop alone would hang the others' all-reduce)."""
        flag = float(STOP.is_set() or time.time() >= t_end or step >= tr.steps)
        if world > 1:
            t = torch.tensor([flag], device=dev)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
            flag = float(t.item())
        return flag > 0

    while not should_stop():
        items = [src.get() for _ in range(tr.batch_seqs)]
        bt = {k: v.to(dev, non_blocking=True) for k, v in make_batch(items, A, tr.anchors, gen,
                                                                       tr.block_min).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        surrogate, st = drafter_loss(model, bt, embed, target, cfg.loss, dtype)
        surrogate.backward()
        if world > 1:  # the head's grads come from per-chunk backward passes: a plain bucketed all-reduce, no DDP
            allreduce_grads(model, world)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        toks_seen += sum(len(x["tokens"]) for x in items)
        if rank == 0 and step % tr.log_every == 0:
            dt = time.time() - t0
            rec = {"step": step, "lr": lr_at(step), "gnorm": float(gn), "seq_tok_s": toks_seen * world / dt,
                   "feat_lat_s": (sum(src.lat[-50:]) / max(1, len(src.lat[-50:]))), "feat_err": src.err,
                   "queue": getattr(getattr(src, "q", None), "qsize", lambda: 0)(),
                   **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}}
            print("[dspark] " + json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step - last_save >= tr.save_every:
            last_save = step
            ev = evaluate()
            if ev and rank == 0:
                print("[dspark] DSPARK_EVAL " + json.dumps({"step": step, **ev}), flush=True)
                log.write(json.dumps({"step": step, "eval": ev}) + "\n")
                log.flush()
            save("latest")
    ev = evaluate()
    if ev and rank == 0:
        print("[dspark] DSPARK_EVAL " + json.dumps({"step": step, **ev}), flush=True)
        log.write(json.dumps({"step": step, "eval": ev}) + "\n")
    save("latest")
    STOP.set()
    if world > 1:
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
