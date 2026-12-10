"""Distillation traces from self-hosted teacher models
(docs/nucleus_hybrid_posttraining/teacher_traces.md).

Pipeline (one stage per module, each reads and writes jsonl so stages can run on different
machines and be resumed):

    pool (sources.py) -> decontam (decontam.py) -> dedup (dedup.py) -> embed + cluster caps
    (embed.py, cluster.py) -> difficulty from the student's pass@k (difficulty.py) ->
    adaptive multi-teacher generation (generate.py; agentic tasks through rl.EpisodeRunner,
    agentic.py) -> verification (verify.py) -> student NLL (nll.py) -> selection (select.py)
    -> ChatML conversion + style normalization (convert.py) -> post-translation (translate.py)

Every engine is reached through an OpenAI-compatible HTTP server (client.py), so vLLM,
SGLang or any other server with that API can host a teacher or the student.
"""
