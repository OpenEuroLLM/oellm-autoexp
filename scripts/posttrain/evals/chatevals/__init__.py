"""Generative chat / reasoning eval harness (docs/nucleus_hybrid_posttraining/chat_evals.md).

The harness renders prompts itself (HF tokenizer + chat template, or few-shot text), sends token
ids to any OpenAI-compatible ``/v1/completions`` server (vLLM fork on MN5, upstream vLLM on
JUPITER, an HF server), parses ``<think>`` / ``<tool_call>`` on its side and grades offline.

Modules: ``parsers`` (reasoning / tool-call parsing), ``graders`` (math, multiple choice,
IFEval, BFCL AST, code in the RL sandbox, pass@k), ``tasks`` (task registry, prompts),
``client`` (HTTP client), ``runner`` (generation + grading + summaries).
"""
