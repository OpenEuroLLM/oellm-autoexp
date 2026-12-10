"""Prompt embeddings for the diversity stage.

Back ends:
* ``hf``: a small self-hosted embedding model through transformers -- default
  Qwen3-Embedding-0.6B (on MN5: /gpfs/projects/ehpc533/users/korbip/models/Qwen3-Embedding-0.6B,
  the model of scripts/korbi/cross_doc_seqs/embed_docs.py): last-token pooling with left padding,
  L2-normalized, prompts truncated to ``max_len`` tokens (512: the topic is in the first
  sentences). Length-sorted batches. Expected [est.]: ~3-5k prompts/s per H100 in bf16 at 512
  tokens -> 5M prompts in ~20-30 GPU-min.
* ``http``: an OpenAI-compatible ``/v1/embeddings`` server (vLLM ``--runner pooling``).
* ``hash``: feature hashing of word uni/bi-grams into ``dim`` buckets (tf-idf weighted,
  L2-normalized); CPU, no model -- tests and a fallback for very large pools (~50k prompts/s
  per core).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Sequence

import numpy as np

_TOK = re.compile(r"\w+", re.UNICODE)


def _bucket(s: str, dim: int) -> tuple[int, float]:
    h = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")
    return h % dim, (1.0 if (h >> 63) & 1 else -1.0)


def hash_embed(texts: Sequence[str], dim: int = 1024) -> np.ndarray:
    docs = []
    df: Counter = Counter()
    for t in texts:
        w = [x.lower() for x in _TOK.findall(t)]
        feats = Counter(w + [a + " " + b for a, b in zip(w, w[1:])])
        docs.append(feats)
        df.update(feats.keys())
    n = len(texts)
    out = np.zeros((n, dim), np.float32)
    for i, feats in enumerate(docs):
        for f, c in feats.items():
            j, sign = _bucket(f, dim)
            out[i, j] += sign * (1 + math.log(c)) * math.log((1 + n) / (1 + df[f]))
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-12)


def hf_embed(texts: Sequence[str], model_path: str, batch_size: int = 64, max_len: int = 512,
             device: str = "cuda", instruction: str | None = None) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32)
    model = model.to(device).eval()
    if instruction:
        texts = [f"Instruct: {instruction}\nQuery:{t}" for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                      return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state[:, -1]  # left padding: last position = last token
            h = torch.nn.functional.normalize(h.float(), dim=-1)
            out[idx] = h.cpu().numpy()
    return out


async def http_embed(texts: Sequence[str], client, batch_size: int = 256) -> np.ndarray:
    rows: list[list[float]] = []
    for s in range(0, len(texts), batch_size):
        rows += await client.embeddings(texts[s:s + batch_size])
    x = np.asarray(rows, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
