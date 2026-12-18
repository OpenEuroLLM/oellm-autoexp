#!/usr/bin/env python3
"""Build the SFT data of Megatron's ``--sft --sft-tokenizer-prompt-format chatml`` from HF chat datasets
(docs/nucleus_hybrid_posttraining/README.md §5).

    python scripts/posttrain/sft/build_sft_jsonl.py --out-dir $OUT \
        --source tulu3=/data/tulu3/*.parquet@1.0 --source otr=/data/otr/*.jsonl:sharegpt@2.0 \
        --tokenizer ~/.cache/oellm/tokenizers/tokenizer-256k-agent --pack-seq-length 65536
    # or the sources from a YAML / JSON list: [{name, path (glob or list), format, weight, system}, ...]
    python scripts/posttrain/sft/build_sft_jsonl.py --out-dir $OUT --sources sources.yaml --tokenizer ...

Steps (each writes below --out-dir; manifest.json records the counts of every step):
  1. normalize   every row (jsonl / jsonl.gz / json / parquet) -> one conversation in our schema,
                 normalized/<source>.jsonl ({"id", "source", "messages"}). Input forms (format=auto
                 detects them per row): OpenAI `messages` / `conversations` (role / content,
                 reasoning_content | reasoning | thinking, tool_calls, legacy function_call, tool turns
                 with role tool / function / ipython / observation), ShareGPT `conversations` (from /
                 value; human, gpt, system, tool / observation / function_response, function_call) and
                 prompt / response pairs (prompt|instruction|question|input, response|output|answer|
                 completion). Inline "<think>..." at the start of an answer becomes reasoning_content,
                 inline <tool_call> JSON blocks become tool_calls, a <tool_response> wrapper of a tool
                 turn is removed (the renderer adds it), row-level `tools` / `functions` go to the first
                 message. Messages keep the same five keys (role, content, reasoning_content,
                 tool_calls, tools; plus "train": false on an assistant message that must carry no
                 loss, from the message or the row's meta.train_from_message; Megatron's SFTDataset
                 ignores it, build_chat_mask_data.py applies it); tool schemas and call arguments are
                 JSON strings, so Arrow (the HF datasets loader of SFTDataset) keeps them as they are.
                 Dropped: no assistant turn, an empty assistant turn, unparsable rows; trailing
                 non-assistant turns are cut.
  2. decon       optional. --decon-export DIR writes the text view the decontamination scanner reads
                 (scripts/flag_decontam, docs/flag_post_decontamination.md): a Megatron tree with one
                 document per conversation (ChatML rendering + <eos>, int32, as the pretraining shards)
                 DIR/<source>/sft_text_document.{bin,idx}, DIR/<source>/sft_ids.txt (conversation id per
                 document), DIR/datamix.txt, and DIR/<source>/text.jsonl ({"id", "text"}). Run the scan and
                 finalize with ROOT=DIR (run_step.sh scan / finalize); then --decon-drop OUT (finalize's
                 --out) drops every document listed in OUT/<source>/sft_text_document.removed.npz.
                 --decon-export alone stops after the export (no packing) unless --continue.
  3. weight      per source: the conversations x weight (floor(w) copies + a seeded random fraction),
                 after holding out --valid-fraction (at most --valid-max) per source for valid.jsonl.
  4. pack        with --tokenizer and --pack-seq-length L: shuffled, best-fit into packs of <= L tokens
                 (the Megatron SFT tokenization incl. <bos>, so SFTDataset never truncates); conversations
                 longer than L are dropped. A line = {"messages": [conversation, ...], "ids": [...]}:
                 SFTDataset makes one cu_seqlens segment per conversation. Without packing (L = 0):
                 one conversation per line, same form.
Outputs: train.jsonl, valid.jsonl (if any held out), manifest.json (with the Megatron
--train-data-path / --valid-data-path values).
"""

from __future__ import annotations

import argparse
import bisect
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import random
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SFT_TOKENIZER_PY = ROOT / "submodules/Megatron-LM/megatron/core/tokenizers/text/libraries/sft_tokenizer.py"

ROLE = {
    "system": "system", "developer": "system",
    "user": "user", "human": "user", "prompter": "user",
    "assistant": "assistant", "gpt": "assistant", "model": "assistant", "bot": "assistant", "chatgpt": "assistant",
    "function_call": "assistant",
    "tool": "tool", "function": "tool", "ipython": "tool", "observation": "tool", "function_response": "tool",
    "tool_response": "tool",
}
PROMPT_KEYS = ("prompt", "instruction", "question", "query", "input", "problem")
RESPONSE_KEYS = ("response", "output", "answer", "completion", "solution", "generated_text")
REASONING_KEYS = ("reasoning_content", "reasoning", "thinking", "thought")
KEYS = ("role", "content", "reasoning_content", "tool_calls", "tools")
_THINK = re.compile(r"^\s*<think>\n?(.*?)\n?</think>\s*", re.S)
_TOOL_CALL = re.compile(r"\s*<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_HEADER = b"MMIDIDX\x00\x00"


def load_sft_module():
    """megatron/core/tokenizers/text/libraries/sft_tokenizer.py by path (needs numpy + transformers only)."""
    spec = importlib.util.spec_from_file_location("oellm_sft_tokenizer", SFT_TOKENIZER_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- reading

def iter_rows(path: str):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            yield from pf.read_row_group(rg).to_pylist()
        return
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        if path.endswith(".json") or path.endswith(".json.gz"):
            data = json.load(fh)
            yield from (data if isinstance(data, list) else data.get("data", []))
            return
        for line in fh:
            if line.strip():
                yield json.loads(line)


def source_files(path) -> list[str]:
    pats = path if isinstance(path, list) else [path]
    files = sorted(f for p in pats for f in glob.glob(os.path.expanduser(p)))
    if not files:
        raise FileNotFoundError(f"no input files for {path}")
    return files


# ---------------------------------------------------------------- normalizing

def _text(c) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join((p.get("text") or "") if isinstance(p, dict) else str(p) for p in c)
    return str(c)


def _json(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def _dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def _canon_args(args) -> str:
    """Call arguments as canonical JSON text: Megatron's renderer parses and re-dumps them (as the
    pretraining renderer did), the HF template emits the string as it is, so both give this text.
    A string that is no JSON is stored as a JSON string literal; missing arguments as {}."""
    if args is None:
        return "{}"
    parsed = _json(args)
    if isinstance(args, str) and parsed is args:
        return _dumps(args)
    return _dumps(parsed)


def _call(name, args) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": _canon_args(args)}}


def norm_tool_calls(m: dict) -> list:
    calls = []
    for tc in _json(m.get("tool_calls")) or []:
        tc = _json(tc)
        if not isinstance(tc, dict):
            continue
        fn = _json(tc.get("function")) or tc
        if fn.get("name"):
            calls.append(_call(fn["name"], fn.get("arguments", fn.get("parameters"))))
    fc = _json(m.get("function_call"))
    if isinstance(fc, dict) and fc.get("name"):
        calls.append(_call(fc["name"], fc.get("arguments")))
    return calls


def norm_message(m: dict) -> dict | None:
    if "from" in m and "role" not in m:            # ShareGPT
        role_raw, content = m.get("from"), _text(m.get("value"))
    else:
        role_raw, content = m.get("role"), _text(m.get("content"))
    role = ROLE.get(str(role_raw or "user").lower())
    if role is None:
        return None
    out = dict.fromkeys(KEYS)
    out["role"] = role
    if role == "assistant":
        reasoning = next((_text(m[k]) for k in REASONING_KEYS if m.get(k)), "")
        calls = norm_tool_calls(m)
        if not reasoning:
            hit = _THINK.match(content)
            if hit:
                reasoning, content = hit.group(1), content[hit.end():]
        if str(role_raw).lower() == "function_call" and not calls:   # ShareGPT: the value is the call JSON
            call = _json(content.strip())
            if isinstance(call, dict) and call.get("name"):
                calls.append(_call(call["name"], call.get("arguments", call.get("parameters"))))
                content = ""
        if "<tool_call>" in content:           # inline calls (ShareGPT / Hermes): JSON between the tags
            kept = []
            for raw in _TOOL_CALL.findall(content):
                call = _json(raw)
                if isinstance(call, dict) and call.get("name"):
                    kept.append(_call(call["name"], call.get("arguments", call.get("parameters"))))
                else:
                    kept = None
                    break
            if kept is not None:
                calls += kept
                content = _TOOL_CALL.sub("", content).rstrip()
        out["content"] = content
        out["reasoning_content"] = reasoning.strip() or None
        out["tool_calls"] = calls or None
    elif role == "tool":
        c = content.strip()
        if c.startswith("<tool_response>") and c.endswith("</tool_response>"):
            content = c[len("<tool_response>"):-len("</tool_response>")].strip("\n")
        out["content"] = content
    else:
        out["content"] = content
    # message-level tool schemas (oellm_autoexp/traces/convert.py puts them on the first message);
    # the template renders them as the <tools> block
    tools = _json(m.get("tools"))
    if isinstance(tools, list) and tools:
        out["tools"] = _dumps(tools)
    # per-message loss mask: an assistant message with "train": false carries no loss (student turns before a
    # teacher takeover, student_takeover.md). Only the explicit false is kept, so other rows keep the five keys.
    if role == "assistant" and m.get("train") is False:
        out["train"] = False
    return out


def detect(row: dict) -> str:
    for key in ("messages", "conversations", "conversation", "dialog"):
        msgs = _json(row.get(key))
        if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
            return "sharegpt" if "from" in msgs[0] else "messages"
    if any(row.get(k) for k in PROMPT_KEYS) and any(row.get(k) for k in RESPONSE_KEYS):
        return "pair"
    raise ValueError(f"cannot detect the format of a row with keys {sorted(row)}")


def untrained_prefix(raw, row: dict):
    """``meta.train_from_message: k`` (or a top-level ``train_from_message``) -> ``"train": false`` on the assistant
    messages before index k of the row's own message list (student turns before a teacher takeover,
    student_takeover.md). Returns the (copied) list; unchanged without the key."""
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    k = meta.get("train_from_message", row.get("train_from_message"))
    if k is None or not isinstance(raw, list):
        return raw
    out = []
    for i, m in enumerate(raw):
        m = _json(m)
        if i < int(k) and isinstance(m, dict) and ROLE.get(str(m.get("role") or m.get("from") or "").lower()) == \
                "assistant":
            m = {**m, "train": False}
        out.append(m)
    return out


def to_conversation(row: dict, fmt: str = "auto", system: str | None = None) -> list[dict]:
    """One row -> list of normalized messages (raises ValueError when unusable)."""
    fmt = detect(row) if fmt == "auto" else fmt
    if fmt in ("messages", "sharegpt"):
        key = next(k for k in ("messages", "conversations", "conversation", "dialog") if row.get(k) is not None)
        raw = _json(row[key])
    elif fmt == "pair":
        q = next(_text(row[k]) for k in PROMPT_KEYS if row.get(k))
        if row.get("instruction") and row.get("input"):        # Alpaca: instruction + input
            q = _text(row["instruction"]) + "\n\n" + _text(row["input"])
        a = next(row[k] for k in RESPONSE_KEYS if row.get(k))
        am = {"role": "assistant", "content": _text(a)}
        for k in REASONING_KEYS:
            if row.get(k):
                am["reasoning_content"] = row[k]
        raw = [{"role": "user", "content": q}, am]
    else:
        raise ValueError(f"unknown format {fmt}")
    raw = untrained_prefix(raw, row)
    msgs = []
    for m in raw:
        nm = norm_message(_json(m))
        if nm is None:
            raise ValueError(f"unknown role in {m}")
        msgs.append(nm)
    if system is not None and not (msgs and msgs[0]["role"] == "system"):
        msgs.insert(0, dict(dict.fromkeys(KEYS), role="system", content=system))
    tools = _json(row.get("tools")) or _json(row.get("functions"))
    if isinstance(tools, list) and tools and msgs:
        has_block = msgs[0]["role"] == "system" and "<tools>" in msgs[0]["content"]
        if not has_block:
            msgs[0]["tools"] = _dumps(tools)
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if not msgs:
        raise ValueError("no assistant turn")
    for m in msgs:
        if m["role"] == "assistant" and not (m["content"].strip() or m["reasoning_content"] or m["tool_calls"]):
            raise ValueError("empty assistant turn")
    return msgs


# ---------------------------------------------------------------- sources

def parse_source(spec: str) -> dict:
    """NAME=GLOB[:FORMAT][@WEIGHT]"""
    name, rest = spec.split("=", 1)
    weight = 1.0
    if "@" in rest:
        rest, w = rest.rsplit("@", 1)
        weight = float(w)
    fmt = "auto"
    head, _, tail = rest.rpartition(":")
    if head and tail in ("auto", "messages", "sharegpt", "pair"):
        rest, fmt = head, tail
    return {"name": name, "path": rest, "format": fmt, "weight": weight}


def load_sources(a) -> list[dict]:
    srcs = [parse_source(s) for s in a.source]
    if a.sources:
        text = Path(a.sources).read_text()
        if a.sources.endswith((".yaml", ".yml")):
            import yaml

            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        for d in data:
            srcs.append({"format": "auto", "weight": 1.0, **d})
    names = [s["name"] for s in srcs]
    if not srcs or len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", n) for n in names):
        raise SystemExit(f"need unique source names of [A-Za-z0-9_.-]: {names}")
    return srcs


def normalize_source(src: dict, out_dir: Path, limit: int | None) -> dict:
    stats = {"rows": 0, "kept": 0, "dropped": {}}
    path = out_dir / "normalized" / f"{src['name']}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".tmp", "w", encoding="utf-8") as fo:
        for f in source_files(src["path"]):
            for row in iter_rows(f):
                if limit is not None and stats["rows"] >= limit:
                    break
                cid = f"{src['name']}:{stats['rows']}"
                stats["rows"] += 1
                try:
                    msgs = to_conversation(row, src.get("format", "auto"), src.get("system"))
                except (ValueError, KeyError, StopIteration, TypeError, AttributeError) as e:
                    reason = type(e).__name__ if not isinstance(e, ValueError) else str(e).split(" {")[0][:60]
                    stats["dropped"][reason] = stats["dropped"].get(reason, 0) + 1
                    continue
                fo.write(_dumps({"id": cid, "source": src["name"], "messages": msgs}) + "\n")
                stats["kept"] += 1
    os.replace(str(path) + ".tmp", path)
    return stats


def read_normalized(out_dir: Path, name: str) -> list[dict]:
    with open(out_dir / "normalized" / f"{name}.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# ---------------------------------------------------------------- decontamination hook

def write_megatron(prefix: Path, docs: list[list[int]]) -> None:
    """One document per sequence, int32, as scripts/datamix_v8/tokenize_gt.py writes the pretraining shards."""
    lengths = np.array([len(d) for d in docs], np.int32)
    with open(str(prefix) + ".bin", "wb") as fb:
        for d in docs:
            fb.write(np.asarray(d, np.int32).tobytes())
    pointers = np.zeros(len(lengths), np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1].astype(np.int64) * 4, out=pointers[1:])
    with open(str(prefix) + ".idx", "wb") as f:
        f.write(_HEADER)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", 4))
        f.write(struct.pack("<Q", len(lengths)))
        f.write(struct.pack("<Q", len(lengths) + 1))
        f.write(lengths.tobytes())
        f.write(pointers.tobytes())
        f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes())


def decon_export(convs_by_src: dict, export_dir: Path, sft_mod, hf_tok) -> dict:
    export_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    with open(export_dir / "datamix.txt", "w") as dm:
        for name, convs in convs_by_src.items():
            d = export_dir / name
            d.mkdir(parents=True, exist_ok=True)
            docs = []
            with open(d / "text.jsonl", "w", encoding="utf-8") as ft, open(d / "sft_ids.txt", "w") as fi:
                for c in convs:
                    text, _ = sft_mod.render_oellm_chatml(c["messages"])
                    ft.write(_dumps({"id": c["id"], "text": text}) + "\n")
                    fi.write(c["id"] + "\n")
                    if hf_tok is not None:
                        docs.append(hf_tok(text, add_special_tokens=False)["input_ids"] + [hf_tok.eos_token_id])
            if hf_tok is not None:
                write_megatron(d / "sft_text_document", docs)
                dm.write(f"1.0 {name}/sft_text_document\n")
            stats[name] = {"docs": len(convs), "tokens": int(sum(len(x) for x in docs))}
    return stats


def decon_drop(convs_by_src: dict, export_dir: Path, decon_out: Path) -> dict:
    """Drop the documents finalize.py removed (OUT/<source>/sft_text_document.removed.npz `doc`)."""
    stats = {}
    for name, convs in list(convs_by_src.items()):
        ids = (export_dir / name / "sft_ids.txt").read_text().split()
        have = [c["id"] for c in convs]
        if ids != have:
            raise SystemExit(f"{name}: the export's sft_ids.txt does not match the normalized data (re-export)")
        removed = decon_out / name / "sft_text_document.removed.npz"
        drop = set()
        if removed.exists():
            drop = {ids[int(i)] for i in np.unique(np.load(removed)["doc"])}
        convs_by_src[name] = [c for c in convs if c["id"] not in drop]
        stats[name] = {"flagged": len(drop)}
    return stats


# ---------------------------------------------------------------- weighting, packing

def weighted(convs: list, weight: float, rng: random.Random) -> list:
    whole = int(weight)
    out = list(convs) * whole
    frac = weight - whole
    if frac > 0 and convs:
        out += rng.sample(convs, int(round(frac * len(convs))))
    return out


def pack(lengths: list[int], seq_length: int, window: int = 1024, close_below: int = 32) -> list[list[int]]:
    """Best fit (input order = shuffled) over at most `window` open packs, kept sorted by remaining
    space: a conversation goes into the open pack with the least room that still holds it, else into
    a new one; a pack with < close_below tokens left, or the fullest one when more than `window` are
    open, is closed. Returns the packs as index lists."""
    done, rem, bins, nxt = [], [], {}, 0        # rem: sorted [(remaining, bin id)]
    for i, n in enumerate(lengths):
        k = bisect.bisect_left(rem, (n, -1))
        if k < len(rem):
            room, b = rem.pop(k)
        else:
            room, b, nxt = seq_length, nxt, nxt + 1
            bins[b] = []
        bins[b].append(i)
        room -= n
        if room < close_below:
            done.append(bins.pop(b))
            continue
        bisect.insort(rem, (room, b))
        if len(rem) > window:
            _, b0 = rem.pop(0)
            done.append(bins.pop(b0))
    done += [bins[b] for _, b in rem]
    return done


def _len_worker(args):
    path, convs = args
    global _SFT_TOK
    if _SFT_TOK is None or _SFT_TOK[0] != path:
        _SFT_TOK = (path, load_sft_module().SFTTokenizer(path, "chatml"))
    tok = _SFT_TOK[1]
    return [len(tok.tokenize_conversation(c, return_target=False, add_generation_prompt=False)) for c in convs]


_SFT_TOK = None


def token_lengths(convs: list, tokenizer: str, workers: int) -> list[int]:
    msgs = [c["messages"] for c in convs]
    chunk = 512
    jobs = [(tokenizer, msgs[i:i + chunk]) for i in range(0, len(msgs), chunk)]
    if workers <= 1:
        return [n for j in jobs for n in _len_worker(j)]
    from multiprocessing import Pool

    with Pool(workers) as p:
        return [n for part in p.map(_len_worker, jobs) for n in part]


def write_packs(path: Path, convs: list, lengths: list[int] | None, seq_length: int, rng: random.Random) -> dict:
    order = list(range(len(convs)))
    rng.shuffle(order)
    convs = [convs[i] for i in order]
    long = 0
    if lengths is not None and seq_length > 0:
        lengths = [lengths[i] for i in order]
        keep = [i for i, n in enumerate(lengths) if n <= seq_length]
        long = len(convs) - len(keep)
        convs, lengths = [convs[i] for i in keep], [lengths[i] for i in keep]
        packs = pack(lengths, seq_length)
        rng.shuffle(packs)
    else:
        packs = [[i] for i in range(len(convs))]
    tokens = int(sum(lengths)) if lengths is not None else None
    with open(str(path) + ".tmp", "w", encoding="utf-8") as fo:
        for p in packs:
            fo.write(_dumps({"messages": [convs[i]["messages"] for i in p], "ids": [convs[i]["id"] for i in p]}) + "\n")
    os.replace(str(path) + ".tmp", path)
    fill = tokens / (len(packs) * seq_length) if tokens is not None and seq_length > 0 and packs else None
    return {"conversations": len(convs), "dropped_too_long": long, "packs": len(packs), "tokens": tokens,
            "fill": round(fill, 4) if fill is not None else None}


# ---------------------------------------------------------------- main

def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--source", action="append", default=[], help="NAME=GLOB[:FORMAT][@WEIGHT] (repeatable)")
    ap.add_argument("--sources", help="YAML / JSON list of {name, path, format, weight, system}")
    ap.add_argument("--tokenizer", help="HF tokenizer dir (tokenizer-256k-agent): token counts, packing, decon shards")
    ap.add_argument("--pack-seq-length", type=int, default=65536, help="0: one conversation per line")
    ap.add_argument("--valid-fraction", type=float, default=0.01)
    ap.add_argument("--valid-max", type=int, default=500, help="held-out conversations per source at most")
    ap.add_argument("--limit", type=int, default=None, help="rows read per source (tests / previews)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=1, help="processes for the token counts")
    ap.add_argument("--decon-export", help="write the decontamination scanner's input tree here")
    ap.add_argument("--decon-drop", help="finalize.py --out of a scan over --decon-export: drop its documents")
    ap.add_argument("--continue", dest="cont", action="store_true", help="with --decon-export: also weight + pack")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    srcs = load_sources(a)
    rng = random.Random(a.seed)
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv if argv is None else argv,
                "renderer": str(SFT_TOKENIZER_PY.relative_to(ROOT)),
                "renderer_md5": hashlib.md5(SFT_TOKENIZER_PY.read_bytes()).hexdigest(),
                "tokenizer": a.tokenizer, "seq_length": a.pack_seq_length, "seed": a.seed, "sources": {}}

    convs_by_src = {}
    for s in srcs:
        st = normalize_source(s, out, a.limit)
        manifest["sources"][s["name"]] = {"path": s["path"], "format": s.get("format", "auto"),
                                          "weight": float(s.get("weight", 1.0)), "normalize": st}
        convs_by_src[s["name"]] = read_normalized(out, s["name"])
        print(f"[normalize] {s['name']}: {st['kept']}/{st['rows']} kept {st['dropped'] or ''}", flush=True)

    sft_mod = load_sft_module()
    hf_tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if a.decon_drop:
        if not a.decon_export:
            raise SystemExit("--decon-drop needs --decon-export (the tree the scan ran on: its sft_ids.txt)")
        for name, st in decon_drop(convs_by_src, Path(a.decon_export), Path(a.decon_drop)).items():
            manifest["sources"][name]["decon"] = st
            print(f"[decon] {name}: dropped {st['flagged']}", flush=True)
    elif a.decon_export:
        for name, st in decon_export(convs_by_src, Path(a.decon_export), sft_mod, hf_tok).items():
            manifest["sources"][name]["decon_export"] = st
        print(f"[decon] export written to {a.decon_export}", flush=True)
        if not a.cont:
            (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
            return manifest

    train, valid = [], []
    for s in srcs:
        convs = list(convs_by_src[s["name"]])
        rng.shuffle(convs)
        n_valid = min(a.valid_max, int(round(a.valid_fraction * len(convs)))) if len(convs) > 1 else 0
        valid += convs[:n_valid]
        w = weighted(convs[n_valid:], float(s.get("weight", 1.0)), rng)
        train += w
        manifest["sources"][s["name"]].update({"valid": n_valid, "train_after_weight": len(w)})

    lengths = {}
    if a.tokenizer and a.pack_seq_length > 0:
        uniq = {c["id"]: c for c in train + valid}
        ids = list(uniq)
        lengths = dict(zip(ids, token_lengths([uniq[i] for i in ids], a.tokenizer, a.workers)))
    for name, convs in (("train", train), ("valid", valid)):
        if not convs:
            continue
        ls = [lengths[c["id"]] for c in convs] if lengths else None
        manifest[name] = {"path": str((out / f"{name}.jsonl").resolve()),
                          **write_packs(out / f"{name}.jsonl", convs, ls, a.pack_seq_length, rng)}
        print(f"[pack] {name}: {manifest[name]}", flush=True)
    manifest["megatron"] = {"train_data_path": [manifest["train"]["path"]] if "train" in manifest else None,
                            "valid_data_path": [manifest["valid"]["path"]] if "valid" in manifest else None}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


if __name__ == "__main__":
    main()
