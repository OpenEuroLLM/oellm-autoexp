"""Shared pieces of the anneal source collectors (docs/nucleus_hybrid_posttraining/anneal_data_collection.md):
pinned HF fetches, the typed collection spec, tokenization (tokenizer-256k-agent, exactly as the rest of the anneal
data: no <bos>, <eos> appended, int32 MMIDIDX shards), optional loss-mask sidecars, hash splits and a light n-gram
decontamination against evaluation sets.

Plain text documents: ``Tok.text(text, spans)`` (HF fast tokenizer, add_special_tokens=False; tokens whose character
range overlaps a span get loss level 1 when a sidecar is written). Chat documents: ``Tok.chat(conv)`` = Megatron's
SFT ChatML renderer (sft_tokenizer.SFTTokenizer "chatml"), token-identical to build_chat_mask_data.py, so the same
conversation is the same tokens in the masked CH blocks and in the unmasked G4 / G5 extras.
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SIDECAR_PY = ROOT / "submodules/Megatron-LM/megatron/core/datasets/loss_mask_sidecar.py"
DEFAULT_TOKENIZER = os.environ.get(
    "ANNEAL_TOKENIZER", os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"))
_HEADER = b"MMIDIDX\x00\x00"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sidecar = _load(SIDECAR_PY, "oellm_loss_mask_sidecar_collect")


# ------------------------------------------------------------------------------------------------ typed spec

@dataclasses.dataclass
class SourceSpec:
    """One source of a collection spec (config/posttrain/anneal_collect/*.yaml ``sources:``)."""
    name: str                                   # output dir name: <out_root>/<group_dir>/<name>/megatron-lm
    registry: str                               # name of its config/posttrain/datasets/registry_v0.yaml entry
    adapter: str                                # adapters.ADAPTERS key
    repo: str = ""
    revision: str = ""                          # pinned commit (refs/convert/parquet: the branch's commit)
    files: list[str] = dataclasses.field(default_factory=list)   # allow_patterns of the snapshot
    build: bool = True                          # false = licence pending / large: spec ready, not built by default
    max_files: int = 0                          # 0 = all matching files (large sources: a slice)
    limit: int = 0                              # max input rows / items (0 = all)
    valid_fraction: float = 0.0                 # held out (hash of the doc id) -> <name>/valid (P0.5 sets)
    valid_max_tokens: int = 0                   # stop holding out after this many tokens (0 = no cap)
    max_doc_tokens: int = 65535                 # drop longer documents (+ the <bos> added at load time)
    options: dict = dataclasses.field(default_factory=dict)      # adapter options


@dataclasses.dataclass
class CollectSpec:
    group: str                                  # G2e / G4 / G5
    group_dir: str                              # relative to out_root, e.g. anneal_sources/G2e
    sources: list[SourceSpec]
    decon_refs: list[dict] = dataclasses.field(default_factory=list)   # [{repo, revision, files, fields}]
    decon_ngram: int = 13
    rc: dict = dataclasses.field(default_factory=dict)            # reading-comprehension rendering (G5)


def load_spec(path: str) -> CollectSpec:
    import yaml

    raw = yaml.safe_load(open(path))
    known = {f.name for f in dataclasses.fields(SourceSpec)}
    srcs = []
    for s in raw.get("sources", []):
        extra = set(s) - known
        if extra:
            raise ValueError(f"{path}: source {s.get('name')}: unknown keys {sorted(extra)}")
        srcs.append(SourceSpec(**s))
    top = {k: v for k, v in raw.items() if k != "sources"}
    extra = set(top) - {f.name for f in dataclasses.fields(CollectSpec)}
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    return CollectSpec(sources=srcs, **top)


# ------------------------------------------------------------------------------------------------ fetch

def fetch(src: SourceSpec, cache: str) -> list[str]:
    """The source's files at its pinned revision (snapshot_download with allow_patterns), sorted; max_files cap."""
    from huggingface_hub import snapshot_download

    if not src.repo:                            # local files (e.g. verified synthgen outputs): globs
        out = sorted({f for p in src.files for f in glob.glob(os.path.expanduser(p))})
        return out[: src.max_files] if src.max_files else out
    if src.options.get("head_bytes"):           # the first N bytes of one jsonl file (HTTP range, whole lines)
        return [fetch_head(src, cache, int(src.options["head_bytes"]))]
    allow = src.files or None
    if src.max_files:                           # a slice: list first, download only those files
        import fnmatch

        from huggingface_hub import HfApi

        names = HfApi().list_repo_files(src.repo, repo_type="dataset", revision=src.revision or None)
        allow = sorted(n for n in names if any(fnmatch.fnmatch(n, p) for p in (src.files or ["*"])))[: src.max_files]
    d = snapshot_download(src.repo, repo_type="dataset", revision=src.revision or None,
                          allow_patterns=allow, cache_dir=cache)
    out = sorted(f for p in (src.files or ["**"]) for f in glob.glob(os.path.join(d, p), recursive=True)
                 if os.path.isfile(f))
    out = sorted(set(out))
    return out[: src.max_files] if src.max_files else out


def fetch_head(src: SourceSpec, cache: str, nbytes: int) -> str:
    import requests
    from huggingface_hub import get_token, hf_hub_url

    assert len(src.files) == 1 and src.files[0].endswith(".jsonl"), "head_bytes needs one .jsonl file"
    out = os.path.join(cache, "head", src.repo.replace("/", "__"), f"{src.revision}_{nbytes}_" +
                       os.path.basename(src.files[0]))
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        url = hf_hub_url(src.repo, src.files[0], repo_type="dataset", revision=src.revision or None)
        tok = get_token()
        r = requests.get(url, headers={"Range": f"bytes=0-{nbytes - 1}",
                                       **({"Authorization": f"Bearer {tok}"} if tok else {})}, timeout=600)
        r.raise_for_status()
        body = r.content
        body = body[: body.rfind(b"\n") + 1]           # whole lines only
        with open(out + ".tmp", "wb") as f:
            f.write(body)
        os.replace(out + ".tmp", out)
    return out


def iter_parquet(paths: Sequence[str], columns: Sequence[str] | None = None) -> Iterator[dict]:
    import pyarrow.parquet as pq

    for p in paths:
        pf = pq.ParquetFile(p)
        for g in range(pf.num_row_groups):
            yield from pf.read_row_group(g, columns=list(columns) if columns else None).to_pylist()


def iter_jsonl(paths: Sequence[str]) -> Iterator[dict]:
    import gzip

    for p in paths:
        with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


# ------------------------------------------------------------------------------------------------ docs

@dataclasses.dataclass
class Doc:
    """A rendered document: plain ``text`` (+ loss ``spans`` = character ranges of the answer, used only for the
    sidecar of held-out shards) or a ChatML conversation ``conv``."""
    id: str
    text: str | None = None
    spans: list[tuple[int, int]] | None = None
    conv: list[dict] | None = None
    decon_text: str = ""                        # the text checked against the eval refs (question / context)
    meta: dict = dataclasses.field(default_factory=dict)


def stable_hash(*parts: Any) -> int:
    return int(hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def hash_frac(key: str, salt: str = "") -> float:
    """Deterministic uniform [0, 1) of a key: sha1(key + salt)[:12] / 16^12 -- with no salt exactly
    build_chat_mask_data.is_valid's rule (a held-out row there is held out here)."""
    return int(hashlib.sha1((key + salt).encode()).hexdigest()[:12], 16) / 16 ** 12


def pick(options: Sequence[Any], key: str, salt: str) -> Any:
    return options[stable_hash(key, salt) % len(options)]


# ------------------------------------------------------------------------------------------------ tokenizer

class Tok:
    def __init__(self, path: str = DEFAULT_TOKENIZER):
        from transformers import AutoTokenizer

        self.path = path
        self.hf = AutoTokenizer.from_pretrained(path)
        self.eos = self.hf.eos_token_id
        self.bos = self.hf.bos_token_id
        self._sft = None
        self._mod = None

    def text(self, text: str, spans: Sequence[tuple[int, int]] | None = None):
        """(int32 ids + <eos>, uint8 levels: 1 on tokens overlapping a span and on the <eos>; all 1 without spans)."""
        enc = self.hf(text, add_special_tokens=False, return_offsets_mapping=spans is not None)
        ids = np.asarray(enc["input_ids"] + [self.eos], np.int32)
        if spans is None:
            return ids, np.ones(len(ids), np.uint8)
        lv = np.zeros(len(ids), np.uint8)
        for i, (a, b) in enumerate(enc["offset_mapping"]):
            if any(min(b, e) > max(a, s) for s, e in spans):
                lv[i] = 1
        lv[-1] = 1
        return ids, lv

    def chat(self, conv: list[dict]):
        """(ids without <bos> + <eos>, assistant-only levels) by the SFT ChatML renderer (build_chat_mask_data)."""
        if self._sft is None:
            sys.path.insert(0, str(ROOT / "scripts/posttrain/sft"))
            import build_sft_jsonl as sft_build

            self._mod = sft_build.load_sft_module()
            self._sft = self._mod.SFTTokenizer(self.path, "chatml")
        tokens, target = self._sft.tokenize_conversation(conv, return_target=True, add_generation_prompt=False)
        if len(tokens) and tokens[0] == self.bos:
            tokens, target = tokens[1:], target[1:]
        lv = (np.asarray(target) != self._mod.IGNORE_INDEX).astype(np.uint8)
        ids = np.append(np.asarray(tokens), self.eos).astype(np.int32)
        lv = np.append(lv, np.uint8(1 if conv[-1]["role"] == "assistant" else 0))
        return ids, lv

    def doc(self, d: Doc):
        return self.chat(d.conv) if d.conv is not None else self.text(d.text, d.spans)


# ------------------------------------------------------------------------------------------------ writer

def write_index(path: str, lengths: np.ndarray) -> None:
    lengths = np.asarray(lengths, np.int32)
    pointers = np.zeros(len(lengths), np.int64)
    if len(lengths) > 1:
        np.cumsum(lengths[:-1].astype(np.int64) * 4, out=pointers[1:])
    with open(path, "wb") as f:
        f.write(_HEADER)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", 4))                       # int32
        f.write(struct.pack("<Q", len(lengths)))
        f.write(struct.pack("<Q", len(lengths) + 1))
        f.write(lengths.tobytes())
        f.write(pointers.tobytes())
        f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes())


def read_index(path: str):
    """(lengths int32, pointers int64) of an MMIDIDX .idx (one sequence per document, as written here)."""
    with open(path, "rb") as f:
        assert f.read(9) == _HEADER, path
        struct.unpack("<Q", f.read(8))
        code = struct.unpack("<B", f.read(1))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        struct.unpack("<Q", f.read(8))
        lengths = np.frombuffer(f.read(4 * n), np.int32)
        pointers = np.frombuffer(f.read(8 * n), np.int64)
    assert code == 4, f"{path}: dtype code {code} (int32 expected)"
    return lengths, pointers


class ShardWriter:
    """int32 .bin/.idx, one document per sequence; ``mask=True`` adds the .lossmask sidecar (written last)."""

    def __init__(self, prefix: str, mask: bool = False):
        self.prefix = prefix
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        for ext in (".bin", ".idx", sidecar.SUFFIX, sidecar.META_SUFFIX):
            if os.path.exists(prefix + ext):
                os.remove(prefix + ext)
        self.fb = open(prefix + ".bin", "wb")
        self.mask = sidecar.LossMaskWriter(prefix, (0.0, 1.0), bos_stored=False, drop_continued=True) if mask else None
        self.lengths: list[int] = []
        self.loss_tokens = 0

    def add(self, ids: np.ndarray, levels: np.ndarray) -> None:
        self.fb.write(np.asarray(ids, np.int32).tobytes())
        if self.mask is not None:
            self.mask.add_document(levels)
        self.lengths.append(len(ids))
        self.loss_tokens += int((np.asarray(levels) > 0).sum())

    @property
    def tokens(self) -> int:
        return int(sum(self.lengths))

    def finalize(self, **provenance) -> dict:
        self.fb.close()
        write_index(self.prefix + ".idx", np.asarray(self.lengths, np.int32))
        st = {"docs": len(self.lengths), "tokens": self.tokens, "loss_tokens": self.loss_tokens}
        if self.mask is not None:
            self.mask.finalize(**provenance, **st)
        return st


# ------------------------------------------------------------------------------------------------ decontamination

_WORD = re.compile(r"\w+", re.U)


def norm_words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text or "").lower())


def ngram_keys(text: str, n: int) -> set[int]:
    w = norm_words(text)
    if len(w) < n:
        return {stable_hash("short", " ".join(w))} if w else set()
    return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


class Decon:
    """Drops a document whose decon text shares a word n-gram (default 13) with an evaluation item, or equals a
    short (< n words) eval item. A cheap CPU pre-filter at the item level; the token-level flag_decontam pass
    (scripts/flag_decontam, GPU pool job) over the finished shards stays the gate (P0.4)."""

    def __init__(self, n: int = 13):
        self.n = n
        self.keys: set[int] = set()
        self.short: set[int] = set()
        self.sources: dict[str, int] = {}

    def add_text(self, text: str) -> None:
        w = norm_words(text)
        if not w:
            return
        if len(w) < self.n:
            self.short.add(stable_hash("short", " ".join(w)))
        else:
            self.keys.update(hash(" ".join(w[i:i + self.n])) for i in range(len(w) - self.n + 1))

    def add_refs(self, refs: Sequence[dict], cache: str) -> None:
        for r in refs:
            files = fetch(SourceSpec(name="ref", registry="", adapter="", repo=r["repo"], revision=r.get("revision", ""),
                                     files=r.get("files", [])), cache)
            n0 = len(self.keys) + len(self.short)
            rows = iter_parquet(files) if files and files[0].endswith(".parquet") else iter_jsonl(files)
            for row in rows:
                for f in r["fields"]:
                    v = _get(row, f)
                    for t in (v if isinstance(v, list) else [v]):
                        if isinstance(t, str):
                            self.add_text(t)
            self.sources[r["repo"] + ":" + ",".join(r.get("files", []))] = len(self.keys) + len(self.short) - n0

    def hit(self, text: str) -> bool:
        w = norm_words(text)
        if not w:
            return False
        if len(w) < self.n:
            return stable_hash("short", " ".join(w)) in self.short
        return any(hash(" ".join(w[i:i + self.n])) in self.keys for i in range(len(w) - self.n + 1))


def _get(row: Any, dotted: str) -> Any:
    v = row
    for k in dotted.split("."):
        if isinstance(v, dict):
            v = v.get(k)
        elif isinstance(v, list) and k.isdigit():
            v = v[int(k)] if int(k) < len(v) else None
        else:
            return None
    return v


# ------------------------------------------------------------------------------------------------ misc

def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def chunks(it: Iterable, n: int) -> Iterator[list]:
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf
