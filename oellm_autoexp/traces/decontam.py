"""Decontamination stage for the prompt pool (and for selected traces).

Two back ends, same decision rule family as the flag decontamination
(docs/flag_post_decontamination.md, scripts/flag_decontam):

1. ``scan`` (the production path, any reference size): export the pool as a Megatron tree --
   one document per item, the text a teacher would see (prompt + reference answer / tests) --
   with the same writer the SFT builder uses (``build_sft_jsonl.write_megatron``), run the GPU
   scanner and finalize on it (``scripts/flag_decontam/run_step.sh scan|finalize`` with
   ``ROOT=<export dir>`` and the current reference table, e.g. refs_v6 in
   ``/gpfs/scratch/ehpc533/users/korbip/flag_decon_v*``), then :func:`apply_scan_drops` drops
   every item finalize listed in ``<out>/<group>/pool_text_document.removed.npz``.
2. ``ngram`` (in process, CPU; small reference sets such as the post-training eval prompts of
   plan §7.2, a few million n-grams): word n-grams on the v3 canonical form of the scanner
   (lower case, non-alphanumerics removed, whitespace-insensitive), a sorted int64 hash table,
   and per item the longest run of consecutive matching windows plus the matched fraction.
   An item is contaminated when ``longest_run >= min_run`` words or ``matched_fraction >=
   min_fraction``; texts shorter than n words are matched by their exact canonical form.

Both write ``meta.decontam`` = {"hit": bool, "run": int, "frac": float, "ref": str} so the
drop decision stays reviewable (memory note contamination-negative-claims: a negative claim
needs a positive control -- :func:`positive_control` plants reference texts and checks they
are caught).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .schema import PoolItem, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
_M = np.int64(-7046029254386353131)  # same multiplier as scripts/flag_decontam/common.py


def canonical_words(text: str) -> list[str]:
    """v3 canonical stream on words: lower-cased, every non-alphanumeric removed, empty dropped."""
    out = []
    for w in text.split():
        k = "".join(ch for ch in w.lower() if ch.isalnum())
        if k:
            out.append(k)
    return out


class _Vocab:
    def __init__(self):
        self.ids: dict[str, int] = {}

    def encode(self, words: Sequence[str], grow: bool) -> np.ndarray:
        out = np.empty(len(words), np.int64)
        for i, w in enumerate(words):
            j = self.ids.get(w)
            if j is None:
                if grow:
                    j = self.ids[w] = len(self.ids)
                else:
                    j = -1 - (hash(w) & 0x3FFFFFFF)  # unseen word: matches nothing in the table
            out[i] = j
        return out


def ngram_hashes(ids: np.ndarray, n: int) -> np.ndarray:
    L = len(ids) - n + 1
    if L <= 0:
        return np.empty(0, np.int64)
    h = np.full(L, n * 1_000_003, np.int64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * _M + ids[k:k + L] + 1
    return h


def item_text(item: PoolItem, with_reference: bool = True) -> str:
    """The text that must not be eval data: the prompt and, when present, the reference
    answer / tests / constraints' literal strings."""
    from .sources import INSTRUCTION_SUFFIXES

    prompt = item.user_text()
    for suf in INSTRUCTION_SUFFIXES:  # our own instruction suffixes would dilute the matched fraction
        prompt = prompt.replace(suf, "")
    parts = [prompt]
    v = item.verifier or {}
    if with_reference:
        for key in ("answer", "tests"):
            if isinstance(v.get(key), str):
                parts.append(v[key])
        for c in v.get("cases", [])[:5]:
            parts.append(str(c.get("input", "")))
    return "\n\n".join(p for p in parts if p)


def _parts(item: PoolItem, with_reference: bool) -> list[str]:
    from .sources import INSTRUCTION_SUFFIXES

    prompt = item.user_text()
    for suf in INSTRUCTION_SUFFIXES:
        prompt = prompt.replace(suf, "")
    out = [prompt]
    if with_reference:
        ref = item_text(item, True)[len(item_text(item, False)):].strip()
        if ref:
            out.append(ref)
    return out


class NgramIndex:
    """Sorted hash table of the reference word n-grams (plus exact keys of short texts)."""

    def __init__(self, n: int = 13):
        self.n = n
        self.vocab = _Vocab()
        self.table = np.empty(0, np.int64)
        self.owner: np.ndarray = np.empty(0, np.int32)
        self.short: dict[str, int] = {}
        self.ref_names: list[str] = []

    @classmethod
    def from_texts(cls, texts: Iterable[tuple[str, str]], n: int = 13, min_words: int = 8) -> "NgramIndex":
        """texts: (reference name, text) pairs, e.g. ("aime25", problem)."""
        idx = cls(n)
        hashes, owners = [], []
        names: dict[str, int] = {}
        for name, text in texts:
            words = canonical_words(text)
            if len(words) < min_words:
                continue
            ref = names.setdefault(name, len(names))
            if len(words) < n:
                idx.short[" ".join(words)] = ref
                continue
            h = ngram_hashes(idx.vocab.encode(words, grow=True), n)
            hashes.append(h)
            owners.append(np.full(len(h), ref, np.int32))
        idx.ref_names = list(names)
        if hashes:
            h = np.concatenate(hashes)
            o = np.concatenate(owners)
            order = np.argsort(h, kind="stable")
            idx.table, idx.owner = h[order], o[order]
        return idx

    @classmethod
    def from_refs(cls, paths: Sequence[str], n: int = 13, src_field: str = "src",
                  include: Sequence[str] | None = None) -> "NgramIndex":
        """refs jsonl(.gz) as extract_refs.py writes them ({"src", "text", ...}), or any jsonl
        with a text field; ``include``: keep only these sources (fnmatch patterns)."""
        import fnmatch

        def gen():
            for p in paths:
                for row in read_jsonl(p):
                    src = str(row.get(src_field) or Path(p).stem)
                    if include and not any(fnmatch.fnmatchcase(src, q) for q in include):
                        continue
                    text = row.get("text") or row.get("prompt") or row.get("question") or row.get("problem")
                    if text:
                        yield src, str(text)
        return cls.from_texts(gen(), n=n)

    def __len__(self) -> int:
        return int(self.table.size)

    def match(self, text: str) -> dict:
        words = canonical_words(text)
        if len(words) < self.n:
            ref = self.short.get(" ".join(words))
            hit = ref is not None
            return {"run": len(words) if hit else 0, "frac": float(hit),
                    "ref": self.ref_names[ref] if hit else None}
        h = ngram_hashes(self.vocab.encode(words, grow=False), self.n)
        if not self.table.size:
            return {"run": 0, "frac": 0.0, "ref": None}
        j = np.searchsorted(self.table, h).clip(max=self.table.size - 1)
        found = self.table[j] == h
        if not found.any():
            return {"run": 0, "frac": 0.0, "ref": None}
        # longest run of consecutive matching windows, in words (a run of r windows spans r+n-1)
        best, cur = 0, 0
        for f in found:
            cur = cur + 1 if f else 0
            best = max(best, cur)
        owners = self.owner[j[found]]
        ref = self.ref_names[int(np.bincount(owners).argmax())]
        return {"run": best + self.n - 1, "frac": float(found.mean()), "ref": ref}


def decontaminate(items: Sequence[PoolItem], index: NgramIndex, min_run: int = 25,
                  min_fraction: float = 0.5, with_reference: bool = True
                  ) -> tuple[list[PoolItem], list[PoolItem], dict]:
    """(kept, dropped, stats). Every item gets meta.decontam."""
    kept, dropped = [], []
    by_ref: dict[str, int] = {}
    for it in items:
        # prompt and reference text are matched separately: long tests must not dilute a copied prompt
        parts = _parts(it, with_reference)
        hit, m = False, {"run": 0, "frac": 0.0, "ref": None}
        for text in parts:
            mm = index.match(text)
            h = mm["run"] >= min_run or mm["frac"] >= min_fraction
            if h or (not hit and mm["run"] > m["run"]):
                m = mm
            hit = hit or h
        it.meta["decontam"] = {"hit": hit, **m}
        if hit:
            dropped.append(it)
            by_ref[m["ref"]] = by_ref.get(m["ref"], 0) + 1
        else:
            kept.append(it)
    return kept, dropped, {"items": len(items), "dropped": len(dropped), "by_ref": by_ref,
                           "table_ngrams": len(index), "n": index.n, "min_run": min_run,
                           "min_fraction": min_fraction}


def positive_control(index: NgramIndex, ref_texts: Sequence[str], min_run: int = 25,
                     min_fraction: float = 0.5) -> float:
    """Recall on planted reference texts (wrapped in a few words of noise): must be ~1."""
    if not ref_texts:
        return float("nan")
    hits = 0
    for t in ref_texts:
        m = index.match(f"Solve the following problem. {t} Show your work.")
        hits += m["run"] >= min_run or m["frac"] >= min_fraction
    return hits / len(ref_texts)


# ---------------------------------------------------------------- the GPU scanner path


def _sft_builder():
    path = ROOT / "scripts/posttrain/sft/build_sft_jsonl.py"
    spec = importlib.util.spec_from_file_location("oellm_build_sft_jsonl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def export_for_scan(items: Sequence[PoolItem], export_dir: str | Path, tokenizer_path: str,
                    group: str = "pool", with_reference: bool = True) -> dict:
    """Megatron tree for scripts/flag_decontam (ROOT=export_dir): <group>/pool_text_document
    .{bin,idx} (one document per item: its text + <eos>), <group>/pool_ids.txt, datamix.txt."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    builder = _sft_builder()
    d = Path(export_dir) / group
    d.mkdir(parents=True, exist_ok=True)
    docs = []
    with open(d / "pool_ids.txt", "w") as fi:
        for it in items:
            fi.write(it.id + "\n")
            docs.append(tok(item_text(it, with_reference), add_special_tokens=False)["input_ids"]
                        + [tok.eos_token_id])
    builder.write_megatron(d / "pool_text_document", docs)
    (Path(export_dir) / "datamix.txt").write_text(f"1.0 {group}/pool_text_document\n")
    return {"docs": len(docs), "tokens": int(sum(len(x) for x in docs)), "dir": str(d)}


def apply_scan_drops(items: Sequence[PoolItem], export_dir: str | Path, decon_out: str | Path,
                     group: str = "pool") -> tuple[list[PoolItem], list[PoolItem]]:
    """Drop the documents finalize.py removed (<decon_out>/<group>/pool_text_document.removed.npz)."""
    ids = (Path(export_dir) / group / "pool_ids.txt").read_text().split()
    if ids != [it.id for it in items]:
        raise ValueError("pool_ids.txt does not match the items (re-export)")
    removed = Path(decon_out) / group / "pool_text_document.removed.npz"
    drop = set()
    if removed.exists():
        drop = {ids[int(i)] for i in np.unique(np.load(removed)["doc"])}
    kept, dropped = [], []
    for it in items:
        it.meta["decontam_scan"] = {"hit": it.id in drop}
        (dropped if it.id in drop else kept).append(it)
    return kept, dropped


def write_refs_jsonl(path: str | Path, rows: Iterable[tuple[str, str]]) -> int:
    """Small helper for building an eval-prompt reference file {"src", "text"}."""
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for src, text in rows:
            fh.write(json.dumps({"src": src, "text": text}, ensure_ascii=False) + "\n")
            n += 1
    return n
