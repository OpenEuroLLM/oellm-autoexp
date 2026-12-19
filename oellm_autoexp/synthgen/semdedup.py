"""``SemanticDedupStep``: export-time semantic near-dup removal and cluster caps of generated prompts
(docs/nucleus_hybrid_posttraining/semantic_breadth.md §4). The config classes live here without numpy / torch at
import time (the fleet driver's env has neither and registers every step); the work is ``semantic.dedup_files``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from compoconf import ConfigInterface, register

from .steps import BaseStep, ExportContext

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(kw_only=True)
class EmbedderConfig(ConfigInterface):
    """``kind``: ``hf`` (``model`` = HF repo id or local dir; ``pooling`` mean | cls; ``prefix`` e.g. ``"query: "``
    for e5) or ``hash`` (char-trigram feature hashing into ``dim``, no model). ``device``: auto | cpu | cuda."""

    kind: str = "hf"
    model: str = DEFAULT_MODEL
    pooling: str = "mean"
    prefix: str = ""
    max_length: int = 256
    batch_size: int = 128
    device: str = "auto"
    dim: int = 512
    fp16: bool = True


@dataclass(kw_only=True)
class SemanticDedupStepConfig(ConfigInterface):
    """Semantic near-dup removal + cluster caps of the kept records' first user turn (module docstring).

    Tasks: ``tasks`` (names, priority order) and / or every task with one of ``tags``. ``per_task``: one pool per
    task (else one pool over all selected tasks, task order = priority, then hash rank of the record id).
    ``cluster_size``: mean items per k-means cluster (k = n / cluster_size). ``threshold``: cosine above which a
    lower-priority item of the same cluster is a duplicate (0.9 with the default MiniLM paraphrase model; see
    semantic_breadth.md §2 for the human baseline). ``max_per_cluster`` / ``cap_factor``: per-cluster caps (0 = off).
    ``dry_run_stats``: log the stats, drop nothing. Memory: n x dim fp32 embeddings (384-d: 1.5 kB per record) +
    the records' prompts; run it on a GPU node for 10^6+ records."""

    class_name: str = "SemanticDedupStep"
    tasks: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=lambda: ["spec"])
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    per_task: bool = True
    cluster_size: int = 1000
    threshold: float = 0.9
    max_per_cluster: int = 0
    cap_factor: float = 0.0
    seed: int = 0
    top_clusters: int = 10
    dry_run_stats: bool = False


@register
class SemanticDedupStep(BaseStep):
    config: SemanticDedupStepConfig
    scope = "plan"

    def validate(self) -> None:
        c = self.config
        if not 0.0 < c.threshold <= 1.0:
            raise ValueError("SemanticDedupStep.threshold must be in (0, 1]")
        if c.cluster_size < 1:
            raise ValueError("SemanticDedupStep.cluster_size must be >= 1")
        if c.embedder.kind not in ("hf", "hash"):
            raise ValueError(f"SemanticDedupStep.embedder.kind must be hf | hash, got {c.embedder.kind!r}")

    def selected(self, ctx: ExportContext) -> list:
        c = self.config
        by_name = {t.name: t for t in ctx.tasks if t.name in ctx.records}
        names = [n for n in c.tasks if n in by_name]
        names += [t.name for t in ctx.tasks if t.name in by_name and t.name not in names
                  and set(c.tags) & set(t.tags or [])]
        return [by_name[n] for n in names]

    def run(self, ctx: ExportContext) -> None:
        tasks = self.selected(ctx)
        if not tasks:
            return
        if ctx.dry_run:
            print(f"[export] semantic dedup over {[t.name for t in tasks]} (dry run: skipped)", flush=True)
            return
        from .semantic import dedup_files, make_embedder, rewrite_semantic

        embedder = make_embedder(self.config.embedder)
        files = {t.name: Path(ctx.records[t.name]) for t in tasks}
        pools = [{n: p} for n, p in files.items()] if self.config.per_task else [files]
        summary = {}
        for pool in pools:
            drops, st = dedup_files(pool, embedder, self.config)
            summary["+".join(pool)] = st
            for name, src in pool.items():
                if self.config.dry_run_stats:
                    continue
                dst = src.with_suffix(".semdedup.jsonl")
                rewrite_semantic(src, dst, drops[name])
                ctx.records[name] = dst
                ctx.report.setdefault("tasks", {}).setdefault(name, {})["semantic_dup"] = {
                    "records": st.get("records", {}).get(name, 0), "dropped": len(drops[name])}
        ctx.report["semantic_dedup"] = summary
        print("[export] semantic dedup: " + json.dumps({k: {"items": v.get("items"), "dup": v.get("dup"),
                                                              "capped": v.get("capped")} for k, v in summary.items()}),
              flush=True)


__all__ = ["EmbedderConfig", "SemanticDedupStep", "SemanticDedupStepConfig", "DEFAULT_MODEL"]
