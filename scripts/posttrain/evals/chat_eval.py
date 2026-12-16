#!/usr/bin/env python3
"""Chat / reasoning eval of one served model over a suite profile.

    python scripts/posttrain/evals/chat_eval.py --base-url http://127.0.0.1:8000 \
        --tokenizer <model dir> [--chat-template oellm_autoexp/hf_export/chat_template_oellm.jinja] \
        --suite config/eval_tasks/chat_suite_v1.yaml --profile thinking \
        --data-dir <prepared data> --out <results dir>/<model>/<profile> [--tasks aime24,math500]

The server is any OpenAI-compatible /v1/completions endpoint that accepts token-id prompts
(vLLM). ``--print-prompts K`` renders K prompts per task without a server. ``--grade-only``
re-grades existing samples. Rerunning the same command resumes. See
docs/nucleus_hybrid_posttraining/chat_evals.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chatevals import runner  # noqa: E402
from chatevals.tasks import get_task  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--suite", default=str(REPO / "config/eval_tasks/chat_suite_v1.yaml"))
    ap.add_argument("--profile", default="thinking")
    ap.add_argument("--tasks", default=None, help="comma list (default: all tasks of the profile)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=None, help="served model name (default: the first served)")
    ap.add_argument("--tokenizer", required=True, help="model dir with the tokenizer")
    ap.add_argument("--chat-template", default=None, help="template file overriding the tokenizer's")
    ap.add_argument("--thinking", choices=["on", "off", "default"], default=None,
                    help="override the profile's enable_thinking (default: from the profile)")
    ap.add_argument("--prefill", default=None, help='override the profile\'s prefill (e.g. "<think>\\n"; "" = none)')
    ap.add_argument("--mode-flag", choices=["on", "off"], default=None,
                    help="override the profile's mode_flag (/think | /no_think system line)")
    ap.add_argument("--template-kwargs", default=None,
                    help="JSON dict of extra chat-template kwargs merged over the profile's (e.g. Qwen4 "
                         "reasoning_effort)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens-cap", type=int, default=None)
    ap.add_argument("--n", type=int, default=None, help="override samples per prompt")
    ap.add_argument("--chunk-tokens", type=int, default=None,
                    help="generate each sample in segments of this many tokens (resumable per "
                         "segment; for servers that get killed, e.g. MN5 login GPUs)")
    ap.add_argument("--judge-url", default=None, help="judge server for judged tasks (arenahard_v2, "
                    "alpacaeval); default $OELLM_JUDGE_URL; without one judged tasks stay pending")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-template", default="pairwise_arenahard_v2", help="config/judges/<name>.yaml")
    ap.add_argument("--judge-mode", choices=["average", "consistent"], default="average")
    ap.add_argument("--judge-no-think", action="store_true",
                    help="judge chat_template_kwargs enable_thinking=false (Qwen3-style judges)")
    ap.add_argument("--judge-cache", default=None, help="judge cache JSONL (default <out>/judge_cache.jsonl)")
    ap.add_argument("--judge-concurrency", type=int, default=32)
    ap.add_argument("--presence-penalty", type=float, default=None,
                    help="override the profile's presence_penalty (Qwen3 instruct: 1.5)")
    ap.add_argument("--concurrency", type=int, default=256, help="sequences in flight")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sandbox-require", default="net,fs",
                    help="isolation the code sandbox must provide ('' = none)")
    ap.add_argument("--workspace-root", default=None, help="node-local dir for code workspaces")
    ap.add_argument("--label", default=None)
    ap.add_argument("--grade-only", action="store_true")
    ap.add_argument("--detect-template-prefill", action="store_true",
                    help="with --grade-only: still load the tokenizer to detect a template that opens <think>")
    ap.add_argument("--print-prompts", type=int, default=0)
    args = ap.parse_args(argv)

    import yaml

    runner.setup_logging()
    suite = yaml.safe_load(Path(args.suite).read_text())
    tasks = [t for t in (args.tasks or "").split(",") if t] or None
    runs = runner.load_profile(suite, args.profile, tasks, args.limit, args.max_tokens_cap, args.n,
                               args.chunk_tokens)
    if args.presence_penalty is not None:
        for r in runs:
            r.presence_penalty = args.presence_penalty or None
    if args.thinking is not None:
        for r in runs:
            r.thinking = {"on": True, "off": False, "default": None}[args.thinking]
    for r in runs:
        if args.prefill is not None:
            r.prefill = args.prefill.encode().decode("unicode_escape") or None
        if args.mode_flag is not None:
            r.mode_flag = args.mode_flag == "on"
        if args.template_kwargs:
            r.template_kwargs = {**(r.template_kwargs or {}), **json.loads(args.template_kwargs)}
    thinking_modes = {r.thinking for r in runs}
    if len(thinking_modes) > 1:
        raise SystemExit("one thinking mode per run (split the profile)")
    r0 = runs[0]

    renderer = None
    if not args.grade_only or args.detect_template_prefill:
        from chatevals.client import Renderer
        renderer = Renderer(args.tokenizer, args.chat_template, thinking=thinking_modes.pop(),
                            prefill=r0.prefill, mode_flag=r0.mode_flag, thinking_level=r0.thinking_level,
                            template_kwargs=r0.template_kwargs)
        # templates that open the thinking block themselves (Qwen3.5, Qwen3-Thinking-2507): the completion starts
        # inside <think>; without this, a truncated or unclosed thought would be graded as a visible answer
        tp = renderer.template_prefill()
        if tp and not r0.prefill:
            print(f"[chat_eval] the chat template opens thinking ({tp!r}): parsed as a prefill", file=sys.stderr)
            for r in runs:
                r.prefill = tp

    if args.print_prompts:
        for r in runs:
            task = get_task(r.task)
            for rec in task.load(args.data_dir, args.print_prompts):
                ids, req = runner.build_prompt(task, rec, r, renderer)
                text = renderer.tok.decode(ids)
                print(f"===== {r.task}/{rec['id']} ({len(ids)} tokens, style {r.style})")
                print(text if len(text) < 6000 else text[:3000] + "\n[...]\n" + text[-2500:])
        return 0

    client = None
    if not args.grade_only:
        from chatevals.client import CompletionClient
        client = CompletionClient(args.base_url, args.model)
    header = {"label": args.label, "model": args.model or (client.model if client else None),
              "tokenizer": args.tokenizer, "chat_template": args.chat_template,
              "profile": args.profile, "suite": args.suite, "data_dir": args.data_dir,
              "base_url": args.base_url, "renderer": renderer.info() if renderer else None}
    req = tuple(x for x in args.sandbox_require.split(",") if x)
    judge = None
    if any(get_task(r.task).judged for r in runs) and (args.judge_url or os.environ.get("OELLM_JUDGE_URL")):
        from oellm_autoexp.judges import JudgeClient, load_template
        jc = JudgeClient(args.judge_url, args.judge_model, concurrency=args.judge_concurrency,
                         cache_path=args.judge_cache or str(Path(args.out) / "judge_cache.jsonl"),
                         chat_template_kwargs={"enable_thinking": False} if args.judge_no_think else None)
        judge = runner.JudgeSpec(jc, load_template(args.judge_template), mode=args.judge_mode)
    try:
        metrics = runner.run_suite(runs, args.data_dir, Path(args.out), client, renderer,
                                   concurrency_seqs=args.concurrency, seed=args.seed,
                                   sandbox_require=req, workspace_root=args.workspace_root,
                                   header=header, grade_only=args.grade_only, judge=judge)
    except runner.ServerLost as e:
        print(f"[chat_eval] {e}", file=sys.stderr)
        return 75  # EX_TEMPFAIL: the caller restarts the server and reruns
    print(json.dumps({m["task"]: m["score"] for m in metrics}, indent=1))
    incomplete = [m["task"] for m in metrics
                  if m["items"] + m["items_failed"] < m["items_expected"]]
    for m in metrics:  # per-task markers (mn5_login_loop.sh runs one task per round)
        tmark = Path(args.out) / m["task"] / "COMPLETE"
        if m["task"] in incomplete:
            tmark.unlink(missing_ok=True)
        else:
            tmark.write_text("ok\n")
    marker = Path(args.out) / "COMPLETE"
    if incomplete:
        marker.unlink(missing_ok=True)
        print(f"[chat_eval] incomplete: {incomplete}; rerun to resume", file=sys.stderr)
        return 75
    marker.write_text(",".join(m["task"] for m in metrics) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
