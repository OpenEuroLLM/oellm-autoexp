"""LLM judges over self-hosted OpenAI-compatible servers (docs/nucleus_hybrid_posttraining/judge_harness.md).

- ``client``: JudgeClient (``/v1/chat/completions``, deterministic sampling, on-disk cache, retries, threads);
- ``templates``: versioned prompt templates from ``config/judges/*.yaml``;
- ``parse``: verdict / rating / yes-no / JSON-list parsers;
- ``pairwise``: both-order pairwise judging (consistent verdicts or averaged scores), pointwise ratings;
- ``stats``: win rates with bootstrap CIs, AlpacaEval-LC-style length-controlled win rate, Arena-Hard-style
  battle scores, Cohen's / Fleiss' kappa, Spearman;
- ``rubric``: rubric generation (teacher, offline) and per-item / batched rubric judging -> weighted score;
- ``reward``: the ``rubric_judge`` RL verifier (registered in ``oellm_autoexp.rl.rewards``);
- ``metaeval``: judge vs human labels (Judge Calibration Bench export), swap consistency, length / position bias.

Pure stdlib (+ PyYAML for templates), so it runs in the vLLM env, the training image and the harness env alike.
"""

from .client import JudgeClient, strip_reasoning
from .templates import JudgeTemplate, load_template

__all__ = ["JudgeClient", "JudgeTemplate", "load_template", "strip_reasoning"]
