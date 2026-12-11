#!/usr/bin/env python3
"""Pass rate of a served policy on RL task rows, with the RL path's exact prompt and reward: OellmMathAgent's
messages (default system + MATH_SUFFIX), rendered by the oellm chat template (the export's tokenizer; the
repo's template if the export carries none) with <bos>, sent as token ids to /v1/completions (as
megatron/rl/inference/vllm_remote.py does), scored by math_reward. Decides whether a checkpoint gives GRPO a
learning signal (mixed groups: pass@1 well inside (0, 1)).

    python probe_pass_rate.py --server URL --tokenizer DIR --tasks tasks.jsonl [--n 64 --k 8 --max-tokens 512
                              --no-thinking]
Prints PASS_RATE mean=<p> mixed_groups=<frac> solved_all=<frac> none=<frac> mean_len=<tokens> truncated=<frac>.
"""

import argparse
import concurrent.futures as cf
import json
import random
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

from oellm_autoexp.rl.agents import DEFAULT_SYSTEM, MATH_SUFFIX
from oellm_autoexp.rl.chat import split_thinking
from oellm_autoexp.rl.rewards.math_verifier import math_reward

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--tasks", required=True)
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--show", type=int, default=2)
ap.add_argument("--no-thinking", action="store_true")
ap.add_argument("--dump", default=None, help="jsonl of all completions")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
if not tok.chat_template:
    tok.chat_template = (Path(__file__).resolve().parents[4] / "oellm_autoexp/hf_export/chat_template_oellm.jinja").read_text()
stop = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id})
rows = [json.loads(l) for l in open(args.tasks)]
random.Random(args.seed).shuffle(rows)
rows = rows[: args.n]


def render(task):
    msgs = [{"role": "system", "content": DEFAULT_SYSTEM},
            {"role": "user", "content": f"{task['problem']}\n\n{MATH_SUFFIX}"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                  enable_thinking=not args.no_thinking)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    return ids if ids[0] == tok.bos_token_id else [tok.bos_token_id] + ids


def ask(task):
    body = {"model": "policy", "prompt": render(task), "n": args.k, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "return_token_ids": True, "skip_special_tokens": False,
            "stop_token_ids": stop}
    req = urllib.request.Request(f"{args.server}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=900))
    res = []
    for ch in out["choices"]:
        text = tok.decode(ch.get("token_ids") or [], skip_special_tokens=False)
        for t in ("<|im_end|>", tok.eos_token):
            text = text[: -len(t)] if text.endswith(t) else text
        _t, visible, closed = split_thinking(text if args.no_thinking or "<think>" in text else "<think>\n" + text)
        res.append((math_reward(visible, task["answer"], ch["finish_reason"], closed), ch["finish_reason"], text,
                    len(ch.get("token_ids") or [])))
    return task, res


with cf.ThreadPoolExecutor(16) as ex:
    results = list(ex.map(ask, rows))
rewards = [[r for r, *_ in res] for _, res in results]
flat = [r for g in rewards for r in g]
lens = [n for _, res in results for *_, n in res]
trunc = sum(f == "length" for _, res in results for _, f, _, _ in res) / len(flat)
for task, res in results[: args.show]:
    print("----", task["problem"][:200], "| gold", task["answer"])
    print(res[0][2][:1000], "| reward", res[0][0])
if args.dump:
    with open(args.dump, "w") as f:
        for task, res in results:
            f.write(json.dumps({"id": task.get("problem_id"), "answer": task["answer"],
                                "completions": [{"reward": r, "finish": fr, "text": t} for r, fr, t, _ in res]}) + "\n")
print(f"PASS_RATE mean={sum(flat)/len(flat):.3f} mixed_groups={sum(0 < sum(g) < len(g) for g in rewards)/len(rewards):.3f} "
      f"solved_all={sum(sum(g) == len(g) for g in rewards)/len(rewards):.3f} none={sum(sum(g) == 0 for g in rewards)/len(rewards):.3f} "
      f"mean_len={sum(lens)/len(lens):.0f} truncated={trunc:.3f} n={len(rows)} k={args.k} thinking={not args.no_thinking}")
