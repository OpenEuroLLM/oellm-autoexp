"""Record schemas and jsonl I/O shared by every stage.

Pool item (one prompt / problem)::

    {"id": "numina15:000123",          # stable, unique: <source>:<row key>
     "source": "numina15",             # source name (config)
     "domain": "math",                 # math | code | science | if | tool | chat | ...
     "prompt": "...",                  # user message text, or
     "messages": [...],                # a conversation prefix (system / user turns)
     "verifier": {...},                # oellm_autoexp.rl.rewards spec (math / code / ifeval /
                                       # qa / answer / composite) or null (chat: no verifier)
     "task": {...},                    # agentic only: the rl/tasks.py task (tools, workspace,
                                       # mock_api, verifier, max_turns)
     "licence": "apache-2.0",
     "language": "en",
     "meta": {...}}                    # anything else: topic, original difficulty, year, cluster,
                                       # pass rates, decontamination hits, ...

Generation record (one teacher sample) and selected trace: see generate.py / select.py.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

DOMAINS = ("math", "code", "science", "if", "tool", "qa", "chat")


@dataclasses.dataclass
class PoolItem:
    id: str
    source: str
    domain: str
    prompt: str | None = None
    messages: list[dict] | None = None
    verifier: dict | None = None
    task: dict | None = None
    licence: str | None = None
    language: str = "en"
    meta: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            raise ValueError("pool item needs an id")
        if self.prompt is None and not self.messages and not self.task:
            raise ValueError(f"pool item {self.id} has neither prompt, messages nor task")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PoolItem":
        known = {f.name for f in dataclasses.fields(cls)}
        extra = {k: v for k, v in d.items() if k not in known}
        item = cls(**{k: v for k, v in d.items() if k in known})
        if extra:
            item.meta = {**extra, **item.meta}
        return item

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return {k: v for k, v in d.items() if v is not None and v != {}}

    def user_text(self) -> str:
        """The text the decontamination / dedup / embedding stages look at."""
        if self.prompt is not None:
            return self.prompt
        msgs = self.messages or (self.task or {}).get("messages") or []
        if msgs:
            return "\n\n".join(str(m.get("content") or "") for m in msgs if m.get("role") != "assistant")
        t = self.task or {}
        return str(t.get("prompt") or t.get("problem") or t.get("question") or "")

    def chat_messages(self, system: str | None = None) -> list[dict]:
        """OpenAI-style message list for a single-turn request."""
        if self.messages:
            msgs = [dict(m) for m in self.messages]
        else:
            msgs = [{"role": "user", "content": self.user_text()}]
        if system and not (msgs and msgs[0]["role"] == "system"):
            msgs.insert(0, {"role": "system", "content": system})
        return msgs


# ---------------------------------------------------------------- text keys

_WS = re.compile(r"\s+")
_NONWORD = re.compile(r"[^\w]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Case / whitespace / punctuation-insensitive form used for exact-duplicate keys."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = _NONWORD.sub(" ", t)
    return _WS.sub(" ", t).strip()


def text_key(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def stable_hash(*parts: Any) -> int:
    """64-bit hash independent of PYTHONHASHSEED (seeds, shard assignment)."""
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return int.from_bytes(h.digest(), "little")


# ---------------------------------------------------------------- jsonl

def _open(path: str | os.PathLike, mode: str):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    with _open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl_many(paths: Iterable[str | os.PathLike]) -> Iterator[dict]:
    for p in paths:
        yield from read_jsonl(p)


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(path: str | os.PathLike, rows: Iterable[Mapping], atomic: bool = True) -> int:
    """Write rows; atomically (tmp + rename) by default. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}") if atomic else path
    n = 0
    with _open(tmp, "w") as fh:
        for r in rows:
            fh.write(dumps(r) + "\n")
            n += 1
    if atomic:
        os.replace(tmp, path)
    return n


def append_jsonl(path: str | os.PathLike, row: Mapping) -> None:
    """Append one line and flush (one write call: concurrent appenders do not interleave
    lines below PIPE_BUF on local file systems; generation gives every worker its own file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(dumps(row) + "\n")
        fh.flush()


def load_pool(paths: str | os.PathLike | Iterable[str | os.PathLike]) -> list[PoolItem]:
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    items = [PoolItem.from_dict(d) for d in read_jsonl_many(paths)]
    seen: set[str] = set()
    for it in items:
        if it.id in seen:
            raise ValueError(f"duplicate pool id {it.id}")
        seen.add(it.id)
    return items


def write_pool(path: str | os.PathLike, items: Iterable[PoolItem]) -> int:
    return write_jsonl(path, (it.to_dict() for it in items))


def shard(items: list, n_shards: int) -> list[list]:
    """Deterministic round-robin shards (keeps the source mix inside every shard)."""
    out: list[list] = [[] for _ in range(max(1, n_shards))]
    for i, it in enumerate(items):
        out[i % len(out)].append(it)
    return out
