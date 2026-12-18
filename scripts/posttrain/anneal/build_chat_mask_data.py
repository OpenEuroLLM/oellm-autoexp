#!/usr/bin/env python3
"""Chat / SFT conversations -> masked chat documents for the single-phase anneal
(docs/nucleus_hybrid_posttraining/single_phase_anneal.md).

    python scripts/posttrain/anneal/build_chat_mask_data.py \
        --input '/path/traces/*.jsonl.gz' --input '/path/tulu3/*.parquet' \
        --out-dir /gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft/<block> \
        --tokenizer /gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent \
        --workers 32 [--valid-fraction 0.002 --valid-max 2000] [--think-weight 1.0]

Output per shard (<out-dir>/<input stem>_<k>_text_document, k = --docs-per-shard input rows each; held-out
conversations go to <out-dir>/valid/...):
  .bin / .idx              int32 tokens, one document per conversation, exactly as the pretraining chat shards:
                           ChatML rendering + <eos>, NO leading <bos> (--dataloader-add-bos adds it at load time)
  .lossmask                one byte per token: the weight level (0 = no loss, 1 = loss, 2 = --think-weight)
  .lossmask.json           metadata (megatron/core/datasets/loss_mask_sidecar.py), written LAST: a shard with it is
                           complete; a rerun skips complete shards and rewrites partial ones (resumable)
plus <out-dir>/datamix.txt ("<tokens> <prefix>" per shard: a Megatron --data-args-path blend of the block),
<out-dir>/valid/datamix.txt and <out-dir>/manifest.json (counts, drops by reason, token histogram).

Rendering = Megatron's SFT ChatML path (sft_tokenizer.SFTTokenizer(..., "chatml"): render_oellm_chatml + one
tokenizer call + character-span masks, token-identical to oellm_autoexp/hf_export/chat_template_oellm.jinja):
  loss 1: every assistant turn's content incl. its <think> block (empty "<think>\\n\\n</think>\\n\\n" without
          reasoning = the no-think convention), its <tool_call> blocks and its closing <|im_end|>; and the final
          <eos> (the conversation ends on an assistant turn: trailing non-assistant turns are cut)
  loss 0: system (incl. the <tools> block), user and tool turns, the "<|im_start|>assistant\\n" headers, the "\\n"
          between turns; the <bos> the dataloader adds
Input rows (jsonl / jsonl.gz / json / parquet; --format auto detects per row, as scripts/posttrain/sft/
build_sft_jsonl.py, whose normalization is reused): OpenAI `messages` (incl. reasoning_content, tool_calls, tool
turns -- what oellm_autoexp/traces writes), ShareGPT `conversations`, prompt / response pairs, and `messages` as a
LIST OF CONVERSATIONS (a packed SFT line): each conversation is its own document.
Dropped (counted in the manifest): unparsable rows, no / empty assistant turn, a token straddling a loss span,
conversations longer than --max-tokens (incl. the <bos> added at load time; default 65536: a conversation that
fits one 64k sequence), fewer than --min-loss-tokens loss tokens, an assistant answer (visible content, not the
reasoning) longer than --max-answer-chars (the hub's document-echo trap; 0 = off); and (unless --keep-bad-targets)
a target with an unclosed <think> (a truncated trace: 65 % of OpenThoughts3's rows, 2026-12-13) or a control token of
the tokenizer's added vocabulary other than <eos> <tool_call> </tool_call> <think> </think> <|im_end|> (literal
"<tools>", "<|im_start|>", "<unk>" in assistant text).
Per-message mask (student_takeover.md): an assistant message with "train": false (or every assistant message before
index k of a row with meta.train_from_message: k) carries no loss; the other turns are unchanged. Rows whose
assistant turns are all untrained drop as few_loss_tokens.
Mode flag (--mode-flag system, the default): a conversation whose assistant turns all reason ("think") or all
carry the empty think block ("no_think") gets "/think" / "/no_think" as the last line of its system turn
(oellm_autoexp/hf_export/chat_template.py apply_mode_flag; the template renders the same with mode_flag=True),
except a --mode-flag-omit fraction (default 0.5, by a hash of the conversation id) that stays unflagged, so the
unflagged behaviour is the data's default. Mixed conversations stay unflagged. Counts in the manifest.
Thinking levels (synthetic_data.md §1): a row with meta.thinking_level low / high gets "/think low" / "/think high"
(always flagged); medium rows get "/think medium" for a third (hash), the rest follow the rule above ("/think" alone
and no flag both mean medium); a conversation that already carries a flag keeps it.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import struct
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SIDECAR_PY = ROOT / "submodules/Megatron-LM/megatron/core/datasets/loss_mask_sidecar.py"
sys.path.insert(0, str(ROOT / "scripts/posttrain/sft"))
sys.path.insert(0, str(Path(__file__).resolve().parent))      # build_chat_packing_plan (doc groups)
sys.path.insert(0, str(ROOT))
import build_sft_jsonl as sft_build  # noqa: E402
from oellm_autoexp.hf_export import chat_template as chat_tpl  # noqa: E402

_HEADER = b"MMIDIDX\x00\x00"
DEFAULT_TOKENIZER = "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sidecar = _load(SIDECAR_PY, "oellm_loss_mask_sidecar")


# ------------------------------------------------------------------------------------------------ rows

def conversations(row: dict, fmt: str, system: str | None) -> list[list[dict]]:
    """A row -> normalized conversations (a packed line = several). Raises ValueError when unusable."""
    msgs = sft_build._json(row.get("messages"))
    if isinstance(msgs, list) and msgs and isinstance(msgs[0], list):
        return [sft_build.to_conversation({"messages": c}, "messages", system) for c in msgs]
    return [sft_build.to_conversation(row, fmt, system)]


def conv_key(row: dict, conv: list[dict], k: int) -> str:
    rid = row.get("id")
    if rid is not None:
        return f"{rid}#{k}"
    return hashlib.sha1(json.dumps(conv, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def is_valid(key: str, fraction: float) -> bool:
    if fraction <= 0:
        return False
    h = int(hashlib.sha1(key.encode()).hexdigest()[:12], 16)
    return h < fraction * 16 ** 12


def mode_flagged(conv: list[dict], key: str, how: str, omit: float, level: str | None = None
                 ) -> tuple[list[dict], str]:
    """(conversation with the mode flag or unchanged, tag: think / no_think / omitted / mixed / off / preset /
    think_low / think_high / think_medium). ``level`` = the row's meta.thinking_level (synthetic_data.md §1):
    low / high are always flagged ("/think low"), medium is split by hash between "/think medium", "/think"
    and unflagged; a conversation that already carries a flag keeps it."""
    if how == "none":
        return conv, "off"
    if chat_tpl.requested_mode(conv) is not None:
        return conv, "preset"
    mode = chat_tpl.conversation_mode(conv)
    if mode is None:
        return conv, "mixed"
    if mode and level in ("low", "high"):
        return chat_tpl.apply_mode_flag(conv, True, level), f"think_{level}"
    if mode and level == "medium" and is_valid(key + "#level", 1 / 3):
        return chat_tpl.apply_mode_flag(conv, True, "medium"), "think_medium"
    if is_valid(key + "#mode", omit):          # the same hash rule as the valid split, another salt
        return conv, "omitted"
    return chat_tpl.apply_mode_flag(conv, mode), "think" if mode else "no_think"


def answer_chars(conv: list[dict]) -> int:
    """Longest visible assistant answer (content without an inline <think> block)."""
    best = 0
    for m in conv:
        if m.get("role") == "assistant":
            c = chat_tpl._text(m.get("content")).lstrip()
            if c.startswith("<think>") and "</think>" in c:
                c = c.split("</think>", 1)[1]
            best = max(best, len(c.strip()))
    return best


# ------------------------------------------------------------------------------------------------ workers
_W: dict = {}


def _init(tokenizer: str, a: dict) -> None:
    mod = sft_build.load_sft_module()
    tok = mod.SFTTokenizer(tokenizer, "chatml")
    hf = tok._tokenizer
    _W.update(mod=mod, tok=tok, eos=hf.eos_token_id, bos=hf.bos_token_id, a=a,
              think=hf.convert_tokens_to_ids("<think>"), end_think=hf.convert_tokens_to_ids("</think>"))
    # control tokens a target may not contain: the added vocabulary minus the ones assistant turns legitimately emit
    ok = {hf.convert_tokens_to_ids(t) for t in ("<tool_call>", "</tool_call>", "<think>", "</think>", "<|im_end|>")}
    ok.add(hf.eos_token_id)
    _W["bad_ids"] = np.array(sorted(set(hf.get_added_vocab().values()) - ok), np.int64)


def _last_turn_start(conv: list[dict]) -> int:
    """Index of the first message after the last user / system turn: the final assistant turn (with its tool
    calls and tool results), the only part trained for rows with ``train_turns: last``."""
    for i in range(len(conv) - 1, -1, -1):
        if conv[i].get("role") in ("user", "system"):
            return i + 1
    return 0


def _prefix_tokens(conv: list[dict], k: int) -> np.ndarray:
    """Tokens (without <bos>) of the first ``k`` messages: a prefix of the whole conversation's tokens (ChatML
    joins turns with a newline before the next "<|im_start|>"; the callers check it)."""
    prefix = _W["tok"].tokenize_conversation(conv[:k], return_target=False, add_generation_prompt=False)
    prefix = np.asarray(prefix[0] if isinstance(prefix, tuple) else prefix)
    if len(prefix) and prefix[0] == _W["bos"]:
        prefix = prefix[1:]
    return prefix


def untrained_turns(conv: list[dict]) -> list[int]:
    """Indices of the assistant messages marked ``"train": false`` (student turns before a teacher takeover,
    docs/nucleus_hybrid_posttraining/student_takeover.md; rows' ``meta.train_from_message`` is expanded into these
    flags by build_sft_jsonl.to_conversation)."""
    return [i for i, m in enumerate(conv) if m.get("role") == "assistant" and m.get("train") is False]


def encode(conv: list[dict], last_turn_only: bool = False):
    """(int32 tokens without <bos>, uint8 levels) of one conversation, or (None, reason).

    ``last_turn_only``: only the final assistant turn carries loss (e.g. valid-correction pushback rows whose
    earlier, deliberately wrong assistant answer must not be trained on). Assistant messages with ``"train": false``
    carry no loss (their header-to-<|im_end|> span is zeroed); a conversation whose last assistant turn is
    untrained gets no loss on the final <eos> either."""
    a, tok = _W["a"], _W["tok"]
    try:
        tokens, target = tok.tokenize_conversation(conv, return_target=True, add_generation_prompt=False)
    except ValueError as e:
        return None, "straddle" if "straddles" in str(e) else "render"
    if len(tokens) and tokens[0] == _W["bos"]:      # the dataloader's --dataloader-add-bos puts it back
        tokens, target = tokens[1:], target[1:]
    levels = (target != _W["mod"].IGNORE_INDEX).astype(np.uint8)
    if last_turn_only:
        k = _last_turn_start(conv)
        if k <= 0 or k >= len(conv):
            return None, "no_last_turn"
        prefix = _prefix_tokens(conv, k)
        if len(prefix) > len(tokens) or not np.array_equal(tokens[: len(prefix)], prefix):
            return None, "last_turn_prefix_mismatch"
        levels[: len(prefix)] = 0
    for i in untrained_turns(conv):
        start, end = _prefix_tokens(conv, i), _prefix_tokens(conv, i + 1)
        if len(end) > len(tokens) or not np.array_equal(tokens[: len(end)], end) or \
                not np.array_equal(end[: len(start)], start):
            return None, "untrained_prefix_mismatch"
        levels[len(start): len(end)] = 0
    last_trained = conv[-1]["role"] == "assistant" and conv[-1].get("train") is not False
    tokens = np.append(tokens, _W["eos"]).astype(np.int32)
    levels = np.append(levels, np.uint8(1 if last_trained else 0))
    if a["think_weight"] != 1.0:                    # level 2 = the reasoning between <think> and </think>
        inside = np.cumsum((tokens == _W["think"]).astype(np.int32) - (tokens == _W["end_think"]).astype(np.int32))
        levels[(inside > 0) & (levels == 1) & (tokens != _W["think"])] = 2
    if len(tokens) + 1 > a["max_tokens"]:
        return None, "too_long"
    if int((levels > 0).sum()) < a["min_loss_tokens"]:
        return None, "few_loss_tokens"
    if not a.get("keep_bad_targets"):
        tgt = tokens[levels > 0]
        if int((tgt == _W["think"]).sum()) != int((tgt == _W["end_think"]).sum()):
            return None, "unclosed_think"
        if np.isin(tgt, _W["bad_ids"]).any():
            return None, "control_token_in_target"
    return (tokens, levels), None


def work(batch: list):
    """[(row, fmt-args)] -> [(key, tokens, levels, mode tag, group id) | (key, None, reason, None, None)]."""
    a = _W["a"]
    out = []
    for row in batch:
        try:
            convs = conversations(row, a["format"], a["system"])
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            out.append((None, None, "unusable:" + str(e)[:40].split(":")[0], None, None))
            continue
        gid = row.get("group_id") or None       # related conversations (anneal_packing.md §5)
        for k, conv in enumerate(convs):
            key = conv_key(row, conv, k)
            if a["max_answer_chars"] and answer_chars(conv) > a["max_answer_chars"]:
                out.append((key, None, "long_answer", None, None))
                continue
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            conv, tag = mode_flagged(conv, key, a["mode_flag"], a["mode_flag_omit"], meta.get("thinking_level"))
            last_only = (meta.get("train_turns") or row.get("train_turns")) == "last"
            enc, why = encode(conv, last_only)
            out.append((key, enc, why, None, None) if enc is None else (key, enc[0], enc[1], tag, gid))
    return out


# ------------------------------------------------------------------------------------------------ writing

class ShardWriter:
    """Streaming .bin/.idx (int32, one sequence per document, as tokenize_gt.py) + the loss-mask sidecar."""

    def __init__(self, prefix: str, weights: list[float]):
        self.prefix = prefix
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        for ext in (".bin", ".idx", sidecar.SUFFIX, sidecar.META_SUFFIX, ".docgroup.npz"):
            if os.path.exists(prefix + ext):
                os.remove(prefix + ext)
        self.fb = open(prefix + ".bin", "wb")
        self.mask = sidecar.LossMaskWriter(prefix, weights, bos_stored=False, drop_continued=True)
        self.lengths: list[int] = []
        self.groups: list = []
        self.loss_tokens = 0

    def add(self, tokens: np.ndarray, levels: np.ndarray, group=None) -> None:
        assert len(tokens) == len(levels)
        self.fb.write(tokens.astype(np.int32).tobytes())
        self.mask.add_document(levels)
        self.lengths.append(len(tokens))
        self.groups.append(group)
        self.loss_tokens += int((levels > 0).sum())

    def finalize(self, provenance: dict) -> dict:
        self.fb.close()
        lengths = np.asarray(self.lengths, np.int32)
        pointers = np.zeros(len(lengths), np.int64)
        if len(lengths) > 1:
            np.cumsum(lengths[:-1].astype(np.int64) * 4, out=pointers[1:])
        with open(self.prefix + ".idx", "wb") as f:
            f.write(_HEADER)
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<B", 4))                       # int32
            f.write(struct.pack("<Q", len(lengths)))
            f.write(struct.pack("<Q", len(lengths) + 1))
            f.write(lengths.tobytes())
            f.write(pointers.tobytes())
            f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes())
        stats = {"docs": len(lengths), "tokens": int(lengths.sum()), "loss_tokens": self.loss_tokens}
        if any(self.groups):                                     # <prefix>.docgroup.npz (chat packing plan)
            from build_chat_packing_plan import write_doc_groups

            stats["grouped_docs"] = write_doc_groups(self.prefix, self.groups, pointers)
        self.mask.finalize(**provenance, **stats)                # last: marks the shard complete
        return stats


def shard_done(prefix: str) -> dict | None:
    meta = prefix + sidecar.META_SUFFIX
    if os.path.exists(meta) and os.path.exists(prefix + ".idx") and os.path.exists(prefix + ".bin"):
        with open(meta) as f:
            return json.load(f)
    return None


def iter_shards(path: str, docs_per_shard: int):
    """(k, rows of shard k) of one input file, streamed."""
    batch, k = [], 0
    for row in sft_build.iter_rows(path):
        batch.append(row)
        if len(batch) == docs_per_shard:
            yield k, batch
            batch, k = [], k + 1
    if batch:
        yield k, batch


def stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".gz", ".jsonl", ".json", ".parquet"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    return base.replace(".", "_")


def git_rev() -> str:
    try:
        import subprocess

        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", action="append", required=True, help="file or glob (repeatable)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--format", default="auto", choices=["auto", "messages", "sharegpt", "pair"])
    ap.add_argument("--system", default=None, help="system prompt for conversations without one")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--batch-rows", type=int, default=256, help="rows per worker task")
    ap.add_argument("--docs-per-shard", type=int, default=200_000, help="input rows per output shard")
    ap.add_argument("--max-tokens", type=int, default=65536, help="drop longer conversations (incl. <bos>)")
    ap.add_argument("--min-loss-tokens", type=int, default=1)
    ap.add_argument("--think-weight", type=float, default=1.0,
                    help="loss weight of the reasoning inside <think>..</think> (level 2; 1.0 = plain 0/1 mask)")
    ap.add_argument("--mode-flag", default="system", choices=["system", "none"],
                    help="system: /think or /no_think as the system turn's last line (single-mode conversations)")
    ap.add_argument("--mode-flag-omit", type=float, default=0.5,
                    help="fraction of single-mode conversations left without the flag (the default behaviour)")
    ap.add_argument("--max-answer-chars", type=int, default=0,
                    help="drop conversations with a visible assistant answer longer than this (0 = off; "
                         "8000 for long-context sets: whole-document echoes)")
    ap.add_argument("--keep-bad-targets", action="store_true",
                    help="keep conversations whose target has an unclosed <think> or a stray control token")
    ap.add_argument("--valid-fraction", type=float, default=0.0, help="held out by a hash of the conversation id")
    ap.add_argument("--valid-max", type=int, default=0, help="stop holding out after this many (0 = no cap)")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many rows per input file (tests)")
    a = ap.parse_args(argv)

    files = sorted({f for p in a.input for f in glob.glob(os.path.expanduser(p))})
    if not files:
        raise SystemExit(f"no input files for {a.input}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights = [0.0, 1.0] + ([a.think_weight] if a.think_weight != 1.0 else [])
    wargs = {"format": a.format, "system": a.system, "max_tokens": a.max_tokens,
             "min_loss_tokens": a.min_loss_tokens, "think_weight": a.think_weight,
             "mode_flag": a.mode_flag, "mode_flag_omit": a.mode_flag_omit, "max_answer_chars": a.max_answer_chars,
             "keep_bad_targets": a.keep_bad_targets}
    renderer_sha = hashlib.sha1(open(sft_build.SFT_TOKENIZER_PY, "rb").read()).hexdigest()
    prov = {"tokenizer": a.tokenizer, "renderer": "megatron sft_tokenizer chatml", "renderer_sha1": renderer_sha,
            "git": git_rev(), "think_weight": a.think_weight, "max_tokens": a.max_tokens,
            "mode_flag": a.mode_flag, "mode_flag_omit": a.mode_flag_omit}
    t0 = time.time()
    drops: dict[str, int] = {}
    modes: dict[str, int] = {}
    hist = np.zeros(8, np.int64)            # < 1k, 2k, 4k, 8k, 16k, 32k, 64k, more
    shards, valid_shards = [], []
    n_valid = 0
    pool = Pool(a.workers, initializer=_init, initargs=(a.tokenizer, wargs)) if a.workers > 1 else None
    if pool is None:
        _init(a.tokenizer, wargs)
    try:
        for path in files:
            for k, rows in iter_shards(path, a.docs_per_shard):
                if a.limit is not None and k * a.docs_per_shard >= a.limit:
                    break
                if a.limit is not None:
                    rows = rows[: a.limit - k * a.docs_per_shard]
                name = f"{stem(path)}_{k:04d}_text_document"
                prefix, vprefix = str(out / name), str(out / "valid" / name)
                done = shard_done(prefix)
                if done is not None and (a.valid_fraction <= 0 or shard_done(vprefix) is not None):
                    shards.append((prefix, done))
                    vd = shard_done(vprefix)
                    if vd is not None:
                        valid_shards.append((vprefix, vd))
                        n_valid += vd["docs"]
                    print(f"[skip] {name}: complete ({done['docs']} docs)", flush=True)
                    continue
                w = ShardWriter(prefix, weights)
                wv = ShardWriter(vprefix, weights) if a.valid_fraction > 0 else None
                batches = [rows[i:i + a.batch_rows] for i in range(0, len(rows), a.batch_rows)]
                results = pool.imap(work, batches) if pool else map(work, batches)
                for res in results:
                    for key, tokens, levels, tag, gid in res:
                        if tokens is None:
                            drops[levels] = drops.get(levels, 0) + 1
                            continue
                        modes[tag] = modes.get(tag, 0) + 1
                        hist[min(7, max(0, int(np.ceil(np.log2(max(len(tokens), 1) / 1024.0)))))] += 1
                        # a group stays in one split (its members attend to each other)
                        if wv is not None and is_valid(gid or key, a.valid_fraction) and \
                                (a.valid_max <= 0 or n_valid < a.valid_max):
                            wv.add(tokens, levels, gid)
                            n_valid += 1
                        else:
                            w.add(tokens, levels, gid)
                src = {"input": path, "shard": k, "rows": len(rows)}
                if wv is not None:
                    valid_shards.append((vprefix, wv.finalize({**prov, **src, "split": "valid"})))
                shards.append((prefix, w.finalize({**prov, **src, "split": "train"})))
                print(f"[done] {name}: {shards[-1][1]['docs']} docs, {shards[-1][1]['tokens']} tokens, "
                      f"{time.time() - t0:.0f}s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    def datamix(path: Path, items):
        with open(path, "w") as f:
            for prefix, st in items:
                if st["tokens"] > 0:
                    f.write(f"{st['tokens']} {prefix}\n")

    datamix(out / "datamix.txt", shards)
    if valid_shards:
        datamix(out / "valid" / "datamix.txt", valid_shards)
    tot = lambda items, k: int(sum(st.get(k, 0) for _, st in items))  # noqa: E731
    manifest = {
        "inputs": files, "args": vars(a), "provenance": prov, "seconds": round(time.time() - t0, 1),
        "train": {"shards": len(shards), "docs": tot(shards, "docs"), "tokens": tot(shards, "tokens"),
                  "loss_tokens": tot(shards, "loss_tokens")},
        "valid": {"shards": len(valid_shards), "docs": tot(valid_shards, "docs"),
                  "tokens": tot(valid_shards, "tokens"), "loss_tokens": tot(valid_shards, "loss_tokens")},
        "dropped (this run; skipped shards not recounted)": drops,
        "mode flags (this run; think / no_think = flagged, omitted, mixed = unflagged)": modes,
        "doc_tokens_histogram (this run) <=1k,2k,4k,8k,16k,32k,64k,more": hist.tolist(),
    }
    tr = manifest["train"]
    manifest["train"]["loss_fraction"] = round(tr["loss_tokens"] / max(1, tr["tokens"]), 4)
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in ("train", "valid")}, indent=1))
    return manifest


if __name__ == "__main__":
    main()
