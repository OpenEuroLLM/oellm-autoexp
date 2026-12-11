"""Scripted-policy smoke episodes for the generated tool environments.

    python -m oellm_autoexp.rl.envs.smoke --tasks web_multihop_val.jsonl data_analysis_val.jsonl \
        repo_bugfix_val.jsonl --n 5 [--web-store web.sqlite] [--backend rlimit] [--require net fs]

:class:`EnvPolicy` plays each task through ``OellmToolUseAgent`` with the fake ChatML interface
(``rl/testing.py``) and real tools: web tasks search + fetch the evidence pages, data tasks write
the family's reference solver to the workspace and run it with ``bash``, bug-fix tasks run the
visible tests, apply the reference patch with ``edit_file`` and run the tests again. Every task
must score 1.0; the same tool calls with a wrong answer / without the fix must score 0.0. This
checks, on the target machine (e.g. inside the training image), that the sandbox, the tools,
python3 and the verifiers work for the generated tasks. Needs Megatron on the path.
"""

import argparse
import asyncio
import json
import re
import sys

def tc(name, **args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


THINK = "<think>\nscripted\n</think>\n\n"


def _role(m):
    return m["role"] if isinstance(m, dict) else m.role


def _content(m):
    return m["content"] if isinstance(m, dict) else m.content


def last_tool_output(conv):
    for m in reversed(conv):
        if _role(m) in ("tool", "user") and "<tool_response>" in _content(m):
            inner = re.findall(r"<tool_response>\n(.*?)\n</tool_response>", _content(m), re.S)
            return inner[-1] if inner else ""
    return ""


class EnvPolicy:
    """Solves a task of any of the three environments with real tool calls; ``fail=True``
    plays the same tool calls but answers wrong / skips the fix."""

    def __init__(self, tasks, fail=False):
        self.by_prompt = {t["prompt"]: t for t in tasks}
        self.fail = fail
        self.seen_outputs = []

    def task_of(self, conv):
        user = next(_content(m) for m in conv if _role(m) == "user")
        return self.by_prompt[user]

    def __call__(self, conv, turn):
        task = self.task_of(conv)
        if turn:
            self.seen_outputs.append(last_tool_output(conv))
        if "evidence" in task:
            return THINK + self.web(task, turn)
        if "question_spec" in task:
            return THINK + self.data(task, conv, turn)
        return THINK + self.bugfix(task, turn)

    def web(self, task, turn):
        ev = task["evidence"]
        if turn == 0:
            return tc("web_search", query=ev[0]["title"])
        if turn <= len(ev):
            return tc("web_fetch", url=ev[turn - 1]["url"])
        if self.fail:
            return "<answer>Atlantis</answer>"
        v = task["verifier"]
        return f"<answer>{v['answers'][0] if 'answers' in v else v['value']}</answer>"

    def data(self, task, conv, turn):
        from . import data_analysis

        if turn == 0:
            return tc("write_file", path="solve.py",
                      content=data_analysis.SOLVERS[task["family"]])
        if turn == 1:
            return tc("bash", command="python3 solve.py '" + json.dumps(task["question_spec"]) + "'")
        out = last_tool_output(conv).strip().splitlines()
        answer = out[-1].strip() if out else ""
        if self.fail:
            answer = "nothing"
        return f"The result is computed from the files.\n<answer>{answer}</answer>"

    def bugfix(self, task, turn):
        patches = [] if self.fail else task["reference_patch"]
        if turn == 0:
            return tc("bash", command="python3 run_tests.py")
        if 1 <= turn <= len(patches):
            p = patches[turn - 1]
            return tc("edit_file", path=p["file"], old_str=p["buggy"], new_str=p["fixed"])
        if turn == len(patches) + 1:
            return tc("bash", command="python3 run_tests.py")
        return "Fixed the bug." if patches else "I could not find the bug."


def _sandbox_cfg(args, workspace_root: str) -> dict:
    sandbox = {"backend": args.backend, "timeout_s": 30, "cpu_time_s": 30, "memory_mb": 2048,
               "workspace_root": workspace_root}
    if args.require is not None:
        sandbox["require"] = args.require
    return sandbox


def main(argv=None) -> int:
    import tempfile

    from ..agents import OellmToolUseAgent
    from ..testing import FakeChatMLInterface

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=5, help="tasks per file")
    ap.add_argument("--web-store", default=None)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--require", nargs="*", default=None)
    args = ap.parse_args(argv)
    bad, report = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        for path in args.tasks:
            agent = OellmToolUseAgent(tasks_path=path, tools=["fs", "exec"],
                                      sandbox=_sandbox_cfg(args, f"{tmp}/ws"),
                                      web_store=args.web_store)
            for task in agent.get_dataset().tasks[:args.n]:
                row = {"id": task["id"]}
                for fail in (False, True):
                    policy = EnvPolicy([task], fail=fail)
                    ep = asyncio.run(agent.run_task_episode(
                        task, FakeChatMLInterface(policy=policy), None))
                    row["fail" if fail else "solve"] = ep.reward
                    if fail is False:
                        row["tool_calls"] = ep.info.get("tool_calls")
                        if ep.reward != 1.0:
                            row["info"] = {k: str(v)[:300] for k, v in ep.info.items()}
                            row["outputs"] = [o[:300] for o in policy.seen_outputs]
                ok = row["solve"] == 1.0 and row["fail"] <= 0.0
                bad += not ok
                report.append(row)
                print(json.dumps(row), flush=True)
    print(json.dumps({"tasks": len(report), "failed": bad}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
