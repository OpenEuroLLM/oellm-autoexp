#!/usr/bin/env python3
"""Audit of G4's SFT-shaped sources as masked chat (CH) candidates for the 2T cooldown
(docs/nucleus_hybrid_posttraining/cooldown_2t_plan.md §2).

Per G4 source of the base mix (the stage views in the token ledger's inventory), a random sample of documents:
  - ChatML share: documents with a ``<|im_start|>`` turn (by docs and by tokens). Only ChatML documents get a mask
    from mask_chatml_shards.py; the rest keep loss 1 everywhere (a no-op view, i.e. not chat).
  - the masked view: loss fraction (assistant-only, mask_chatml_shards.mask_levels, token-weighted).
  - hygiene (chat_shard_check.doc_stats rules + the hub's drop rules, anneal_hub_actions.md): unclosed ``<think>`` in
    the target (truncated trace), stray control tokens in the target, empty answer (no visible answer and no tool
    call), open last turn / no final <eos> (truncated document), runaway reasoning (> ``runaway_reason_tokens``),
    language drift (decoded answers / reasoning of a sub-sample: CJK or Cyrillic letters inside an otherwise
    Latin-script text, answers in another script).
  - usable masked tokens = view tokens x ChatML token share x (1 - token share of documents mask_chatml_shards.py
    zeroes: unclosed think / stray token), and the loss tokens in them.
Joined with the registry decision of each source's generator (config ``registry``, datasets.md §1 rules).

    # MN5 login node, inside the training image (numpy + transformers); resumable, exit 3 = run again
    python scripts/posttrain/anneal/g4_chat_audit.py scan --config config/posttrain/anneal_ledger/g4_chat_audit.yaml
    python scripts/posttrain/anneal/g4_chat_audit.py report --config ... [--out-md f] [--out-json f]
    # both: the bash-backend job config/experiments/korbi/posttrain/anneal_g4_chat_audit_mn5.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import time
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ typed config
@dataclass
class RegistryEntry:
    generator: str = ""          # the model(s) that wrote the responses (from the dataset card)
    decision: str = ""           # ok | ok_attribution | needs_legal | exclude (datasets.md §1)
    kind: str = ""               # chat | agentic | reasoning | text (what the documents are)
    note: str = ""


@dataclass
class AuditConfig:
    inventory: str                                  # the token ledger's inventory (G4 shard list + tokens)
    state: str                                      # per-source results (JSON), resumable
    group: str = "G4"
    docs_per_source: int = 2000
    decode_docs: int = 200                          # sub-sample decoded for the language checks
    decode_max_tokens: int = 4096                   # per document and part (answer / reasoning)
    runaway_reason_tokens: int = 12000              # the hub's 48k-character runaway rule at ~4 chars / token
    seed: int = 1234
    tokenizer: str = "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent"
    max_cpu_s: float = 240.0
    path_map: list = field(default_factory=list)    # ["old=new", ...] applied to the inventory's shard paths
    chatml_ids: dict = field(default_factory=dict)  # {im_start, im_end, assistant, nl}; default: from the tokenizer
    registry: dict = field(default_factory=dict)    # source -> RegistryEntry

    @staticmethod
    def load(path: str) -> "AuditConfig":
        d = yaml.safe_load(open(path)) or {}
        unknown = set(d) - set(AuditConfig.__dataclass_fields__)
        if unknown:
            raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
        reg = {}
        for k, v in (d.get("registry") or {}).items():
            bad = set(v or {}) - set(RegistryEntry.__dataclass_fields__)
            if bad:
                raise SystemExit(f"{path}: registry.{k}: unknown keys {sorted(bad)}")
            reg[k] = RegistryEntry(**(v or {}))
        d["registry"] = reg
        cfg = AuditConfig(**d)
        for p in ("inventory", "state"):
            v = getattr(cfg, p)
            if not os.path.isabs(v):
                setattr(cfg, p, str(ROOT / v))
        cfg.max_cpu_s = float(cfg.max_cpu_s)
        return cfg


# ------------------------------------------------------------------------------------------------ helpers
def cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def script_counts(text: str) -> dict:
    """Letters per script: latin / cjk (Han, kana, Hangul) / cyrillic / other."""
    c = {"latin": 0, "cjk": 0, "cyrillic": 0, "other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if o < 0x250 or 0x1E00 <= o < 0x1F00:
            c["latin"] += 1
        elif 0x400 <= o < 0x530:
            c["cyrillic"] += 1
        elif (0x3040 <= o < 0x3100) or (0x3400 <= o < 0xA000) or (0xAC00 <= o < 0xD7B0) or (0xF900 <= o < 0xFB00):
            c["cjk"] += 1
        else:
            name = unicodedata.name(ch, "")
            c["latin" if "LATIN" in name else "other"] += 1
    return c


def drift_flags(answer: str, reason: str) -> dict:
    a, r = script_counts(answer), script_counts(reason)
    at, rt = max(1, sum(a.values())), max(1, sum(r.values()))
    a_latin = a["latin"] / at >= 0.5
    return {
        # a Latin-script answer with CJK / Cyrillic letters inside (>= 1 % and >= 5 letters): a leak
        "answer_leak": int(a_latin and (a["cjk"] + a["cyrillic"]) >= max(5, 0.01 * at)),
        # reasoning with CJK / Cyrillic letters inside an otherwise Latin trace
        "reason_leak": int(r["latin"] / rt >= 0.5 and (r["cjk"] + r["cyrillic"]) >= max(5, 0.01 * rt)),
        # the answer is not Latin script at all (another language: fine for multilingual sets, drift otherwise)
        "answer_nonlatin": int(sum(a.values()) >= 20 and not a_latin),
    }


def read_index_mm(idx: str, chk):
    """(dtype, lengths, pointers) of a Megatron .idx, memory-mapped (chat_shard_check.read_index reads it whole)."""
    import struct

    import numpy as np

    with open(idx, "rb") as f:
        assert f.read(9) == b"MMIDIDX\x00\x00", idx
        f.read(8)
        code = struct.unpack("<B", f.read(1))[0]
        n = struct.unpack("<Q", f.read(8))[0]
    lengths = np.memmap(idx, dtype=np.int32, mode="r", offset=34, shape=(n,))
    pointers = np.memmap(idx, dtype=np.int64, mode="r", offset=34 + 4 * n, shape=(n,))
    return chk._DTYPES[code], lengths, pointers


# ------------------------------------------------------------------------------------------------ scan
def g4_sources(cfg: AuditConfig) -> dict:
    inv = json.load(open(cfg.inventory))
    pm = [tuple(x.split("=", 1)) for x in cfg.path_map]
    out: dict[str, dict] = {}
    for w, p, s, g in inv["base"]:
        if g != cfg.group:
            continue
        for a, b in pm:
            if p.startswith(a):
                p = b + p[len(a):]
        sh = inv["shards"].get(p) or [0, 0, 0]
        d = out.setdefault(s, {"shards": [], "tokens": 0, "docs": 0, "weight": 0.0})
        d["shards"].append(p)
        d["tokens"] += sh[0]
        d["docs"] += sh[2]
        d["weight"] += w
    return out


def audit_source(name: str, info: dict, cfg: AuditConfig, ids: dict, tok, msk, chk) -> dict:
    import numpy as np

    rng = np.random.default_rng([cfg.seed, zlib.crc32(name.encode())])
    # documents of every shard, sampled proportionally to the shard's documents
    per = []
    for p in info["shards"]:
        dtype, lengths, pointers = read_index_mm(p + ".idx", chk)
        per.append((p, dtype, lengths, pointers))
    ndocs = np.array([len(x[2]) for x in per], np.int64)
    k = int(min(cfg.docs_per_source, ndocs.sum()))
    # without replacement, no O(population) permutation (Specialized-v1.2 has 540M documents)
    total = int(ndocs.sum())
    if 4 * k >= total:
        pick = np.sort(rng.permutation(total)[:k])
    else:
        pick = np.unique(rng.integers(0, total, size=2 * k))
        pick = np.sort(rng.permutation(pick)[:k])
    offs = np.r_[0, np.cumsum(ndocs)]
    toks, lens = [], []
    for si, (p, dtype, lengths, pointers) in enumerate(per):
        sel = pick[(pick >= offs[si]) & (pick < offs[si + 1])] - offs[si]
        if not len(sel):
            continue
        mm = np.memmap(p + ".bin", dtype=dtype, mode="r")
        isz = np.dtype(dtype).itemsize
        for j in sel:
            a = int(pointers[j]) // isz
            n = int(lengths[j])
            toks.append(np.asarray(mm[a:a + n], dtype=np.int64))
            lens.append(n)
        del mm
    lengths = np.array(lens, np.int64)
    tokens = np.concatenate(toks) if toks else np.zeros(0, np.int64)
    starts = np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int64)
    lv = msk.mask_levels(tokens, starts, ids)
    st = chk.doc_stats(tokens, lv, lengths)
    doc = np.repeat(np.arange(len(lengths)), lengths)
    n_start = np.bincount(doc, weights=(tokens == ids["im_start"]), minlength=len(lengths))
    n_end = np.bincount(doc, weights=(tokens == ids["im_end"]), minlength=len(lengths))
    n_asst_hdr = np.zeros(len(lengths))
    hdr = np.nonzero((tokens[:-1] == ids["im_start"]) & (tokens[1:] == ids["assistant"]))[0]
    if len(hdr):
        n_asst_hdr = np.bincount(doc[hdr], minlength=len(lengths)).astype(float)
    # prompt content: tokens outside the loss that are not turn markup (<|im_start|>, the role token after it,
    # <|im_end|>, "\n"); a conversation whose prompt has <= 3 such tokens has no real question (e.g. "user\n-")
    is_s = tokens == ids["im_start"]
    role_tok = np.r_[False, is_s[:-1]]
    markup = is_s | role_tok | (tokens == ids["im_end"]) | (tokens == ids["nl"])
    prompt_content = np.bincount(doc, weights=((lv == 0) & ~markup), minlength=len(lengths))
    chat = n_start > 0
    with_asst = n_asst_hdr > 0
    open_last = n_start > n_end                 # a turn left open at the document end
    no_eos = st["last_eos"] == 0
    bad = chat & ((st["unclosed"] > 0) | (st["stray"] > 0))   # mask_chatml_shards.py zeroes these
    # among the documents mask_chatml_shards.py keeps (an unclosed think has no answer by construction)
    empty = chat & with_asst & ~bad & (st["answer"] == 0) & (st["tool_calls"] == 0)
    think = chat & (st["reason"] > 0)
    runaway = st["reason"] > cfg.runaway_reason_tokens
    tools = chat & (st["tool_calls"] > 0)
    trivial_prompt = chat & (prompt_content <= 3)
    tok_all = max(1, int(lengths.sum()))
    tok_chat = int(lengths[chat].sum())
    tok_bad = int(lengths[bad].sum())
    loss_chat = int(st["loss"][chat & ~bad].sum())
    res = {
        "docs": int(len(lengths)), "tokens_sampled": int(lengths.sum()),
        "chat_docs": float(chat.mean()) if len(lengths) else 0.0,
        "chat_tok": tok_chat / tok_all,
        "asst_docs": float((chat & with_asst).mean()) if len(lengths) else 0.0,
        "loss_frac_chat": (int(st["loss"][chat].sum()) / max(1, tok_chat)),
        "loss_frac_kept": loss_chat / max(1, tok_chat - tok_bad),
        "bad_docs": float(bad.sum() / max(1, chat.sum())), "bad_tok": tok_bad / max(1, tok_chat),
        "unclosed_docs": float(((st["unclosed"] > 0) & chat).sum() / max(1, chat.sum())),
        "stray_docs": float(((st["stray"] > 0) & chat).sum() / max(1, chat.sum())),
        "empty_docs": float(empty.sum() / max(1, (chat & with_asst & ~bad).sum())),
        "open_last_docs": float((open_last & chat).sum() / max(1, chat.sum())),
        "no_eos_docs": float(no_eos.mean()) if len(lengths) else 0.0,
        "think_docs": float(think.sum() / max(1, chat.sum())),
        "runaway_docs": float((runaway & chat).sum() / max(1, chat.sum())),
        "tool_docs": float(tools.sum() / max(1, chat.sum())),
        "trivial_prompt_docs": float(trivial_prompt.sum() / max(1, chat.sum())),
        "turns_p50": float(np.median(st["turns"][chat])) if chat.any() else 0.0,
        "len_p50": float(np.median(lengths)) if len(lengths) else 0.0,
        "len_p95": float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
    }
    # language drift on a decoded sub-sample of the chat documents
    cidx = np.nonzero(chat & ~bad)[0]
    res["decoded"] = 0
    if len(cidx) and tok is not None:
        sub = rng.choice(cidx, size=min(cfg.decode_docs, len(cidx)), replace=False)
        fl = {"answer_leak": 0, "reason_leak": 0, "answer_nonlatin": 0}
        ex = []
        for i in sub:
            s, n = starts[i], lengths[i]
            t, l = tokens[s:s + n], lv[s:s + n]
            # reasoning = target tokens inside <think>..</think>; answer = the other target tokens
            tgt = l != 0
            step = (tgt & (t == chk.THINK)).astype(np.int64) - (tgt & (t == chk.END_THINK)).astype(np.int64)
            inside = np.cumsum(step) > 0
            ans = t[tgt & ~inside][: cfg.decode_max_tokens]
            rea = t[tgt & inside][: cfg.decode_max_tokens]
            a_txt = tok.decode(ans.tolist(), skip_special_tokens=True)
            r_txt = tok.decode(rea.tolist(), skip_special_tokens=True)
            f = drift_flags(a_txt, r_txt)
            for kk in fl:
                fl[kk] += f[kk]
            if (f["answer_leak"] or f["reason_leak"]) and len(ex) < 2:
                ex.append({"answer": a_txt[:300], "reason": r_txt[:300]})
        res["decoded"] = int(len(sub))
        for kk, v in fl.items():
            res[kk] = v / len(sub)
        res["leak_examples"] = ex
    # what a non-ChatML document looks like (format classification by eye)
    nidx = np.nonzero(~chat)[0]
    if len(nidx) and tok is not None:
        i = int(nidx[0])
        res["nonchat_head"] = tok.decode(tokens[starts[i]:starts[i] + 120].tolist(), skip_special_tokens=False)
    if chat.any() and tok is not None:
        i = int(np.nonzero(chat)[0][0])
        res["chat_head"] = tok.decode(tokens[starts[i]:starts[i] + 120].tolist(), skip_special_tokens=False)
    return res


def scan(cfg: AuditConfig) -> int:
    msk = _load("oellm_mask_chatml", ROOT / "scripts/posttrain/anneal/mask_chatml_shards.py")
    chk = _load("oellm_chat_shard_check", ROOT / "scripts/posttrain/anneal/chat_shard_check.py")
    srcs = g4_sources(cfg)
    state = json.load(open(cfg.state)) if os.path.exists(cfg.state) else {}
    res = state.setdefault("sources", {})
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    except Exception as e:  # noqa: BLE001  (decode checks are skipped, the token-level stats still run)
        print(f"no tokenizer ({e}): language checks skipped", flush=True)
    ids = cfg.chatml_ids or state.get("ids") or (msk.chatml_ids(cfg.tokenizer) if tok is not None else None)
    if not ids:
        raise SystemExit("no tokenizer and no chatml_ids in the config: the assistant header id is unknown")
    state["ids"] = ids
    t0 = cpu_s()
    # largest sources first (they matter most)
    for name, info in sorted(srcs.items(), key=lambda x: -x[1]["tokens"]):
        if name in res:
            continue
        if cpu_s() - t0 > cfg.max_cpu_s:
            break
        r = audit_source(name, info, cfg, ids, tok, msk, chk)
        r.update({"view_tokens": info["tokens"], "view_docs": info["docs"], "base_weight": info["weight"],
                  "shards": info["shards"]})
        res[name] = r
        print(f"{name}: chat {r['chat_tok']:.3f} loss {r['loss_frac_kept']:.3f} bad {r['bad_tok']:.3f} "
              f"({cpu_s() - t0:.0f} s CPU)", flush=True)
        _save(cfg.state, state)
    done = all(n in res for n in srcs)
    state.update({"complete": done, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "config": {k: v for k, v in cfg.__dict__.items() if k != "registry"}})
    _save(cfg.state, state)
    print(f"scan: {sum(n in res for n in srcs)}/{len(srcs)} sources" + ("" if done else " -> run again (exit 3)"))
    return 0 if done else 3


def _save(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ report
def usable(r: dict, reg: RegistryEntry | None) -> dict:
    """Masked-view tokens of a source: all ChatML tokens of the view minus the zeroed (bad) documents."""
    tok = r["view_tokens"] * r["chat_tok"] * (1 - r["bad_tok"])
    loss = tok * r["loss_frac_kept"]
    clean = bool(reg) and reg.decision in ("ok", "ok_attribution")
    return {"masked_tokens": tok, "loss_tokens": loss, "clean": clean}


def report(cfg: AuditConfig, out_md: str = "", out_json: str = "") -> int:
    state = json.load(open(cfg.state))
    res = state["sources"]
    rows = []
    for name, r in sorted(res.items(), key=lambda x: -x[1]["view_tokens"]):
        reg = cfg.registry.get(name)
        u = usable(r, reg)
        rows.append((name, r, reg, u))
    B = lambda x: f"{x / 1e9:,.1f}"  # noqa: E731
    pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
    out = [f"G4 chat audit ({state.get('updated', '')}; {cfg.docs_per_source} docs per source, language checks on "
           f"{cfg.decode_docs}). Shares in %; tokens in B. usable = view tokens x ChatML token share x (1 - zeroed "
           "bad-target share).\n",
           "| source | kind | generator | decision | view B | ChatML % tok | loss % (masked) | bad % tok | unclosed think % | "
           "stray % | empty % | no-prompt % | open last turn % | think % | tool % | runaway % | answer leak % | reason leak % | "
           "non-Latin answer % | usable masked B | loss B |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    tot = {"all": [0.0, 0.0], "clean": [0.0, 0.0]}
    for name, r, reg, u in rows:
        g = reg or RegistryEntry()
        out.append(f"| {name} | {g.kind} | {g.generator} | {g.decision or '?'} | {B(r['view_tokens'])} | "
                   f"{pc(r['chat_tok'])} | {pc(r['loss_frac_kept'])} | {pc(r['bad_tok'])} | {pc(r['unclosed_docs'])} | "
                   f"{pc(r['stray_docs'])} | {pc(r['empty_docs'])} | {pc(r.get('trivial_prompt_docs', 0))} | "
                   f"{pc(r['open_last_docs'])} | "
                   f"{pc(r['think_docs'])} | {pc(r['tool_docs'])} | {pc(r['runaway_docs'])} | "
                   f"{pc(r.get('answer_leak', 0))} | {pc(r.get('reason_leak', 0))} | "
                   f"{pc(r.get('answer_nonlatin', 0))} | {B(u['masked_tokens'])} | {B(u['loss_tokens'])} |")
        if r["chat_tok"] >= 0.5:
            tot["all"][0] += u["masked_tokens"]
            tot["all"][1] += u["loss_tokens"]
            if u["clean"]:
                tot["clean"][0] += u["masked_tokens"]
                tot["clean"][1] += u["loss_tokens"]
    out.append(f"\nChatML sources (>= 50 % ChatML tokens): {B(tot['all'][0])} B masked tokens, {B(tot['all'][1])} B "
               f"loss tokens; of them with an ok / ok_attribution generator: {B(tot['clean'][0])} B / "
               f"{B(tot['clean'][1])} B.\n")
    md = "\n".join(out) + "\n"
    if out_md:
        Path(out_md).write_text(md)
    if out_json:
        Path(out_json).write_text(json.dumps(
            {"updated": state.get("updated"), "totals": tot,
             "sources": {n: {**{k: v for k, v in r.items() if k not in ("shards",)}, **u,
                             "registry": (reg.__dict__ if reg else None)} for n, r, reg, u in rows}}, indent=1))
    print(md)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "report", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-md", default="")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args(argv)
    cfg = AuditConfig.load(a.config)
    if a.cmd in ("scan", "run"):
        rc = scan(cfg)
        if rc or a.cmd == "scan":
            return rc
    return report(cfg, a.out_md, a.out_json)


if __name__ == "__main__":
    sys.exit(main())
