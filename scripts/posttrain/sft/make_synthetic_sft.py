#!/usr/bin/env python3
"""Synthetic SFT conversations for the SFT smoke run (config/experiments/korbi/posttrain/
sft_ambitious_smoke_mn5.yaml): every rendering branch of the ChatML format -- plain no-think, thinking,
multi-turn, system prompts, tool schemas with single and parallel tool calls and tool results, and a few
long (multi-thousand-token) conversations -- in the three input forms build_sft_jsonl.py reads (OpenAI
messages, ShareGPT, prompt / response pairs). Arithmetic content, so a model can actually learn it.

    python scripts/posttrain/sft/make_synthetic_sft.py --out-dir $D/raw --n 2000
    python scripts/posttrain/sft/build_sft_jsonl.py --out-dir $D \
        --source chat=$D/raw/chat.jsonl --source sharegpt=$D/raw/sharegpt.jsonl:sharegpt \
        --source pairs=$D/raw/pairs.jsonl:pair@0.5 \
        --tokenizer /gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent --pack-seq-length 8192
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TOOLS = [
    {"type": "function", "function": {
        "name": "calculator", "description": "Evaluate an arithmetic expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "lookup_capital", "description": "Capital city of a country.",
        "parameters": {"type": "object", "properties": {"country": {"type": "string"}}, "required": ["country"]}}},
]
CAPITALS = {"France": "Paris", "Spain": "Madrid", "Italy": "Rome", "Poland": "Warsaw", "Finland": "Helsinki",
            "Greece": "Athens", "Portugal": "Lisbon", "Estonia": "Tallinn"}


def _sum(rng):
    a, b = rng.randint(1, 999), rng.randint(1, 999)
    return f"What is {a} + {b}?", f"{a} + {b} = {a + b}.", f"Add the units, carry, then the rest: {a} + {b} = {a + b}."


def chat_row(rng: random.Random, i: int) -> dict:
    kind = i % 6
    q, a, r = _sum(rng)
    if kind == 0:                                   # plain, no think
        return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
    if kind == 1:                                   # thinking + system
        return {"messages": [{"role": "system", "content": "You are a careful math tutor."},
                             {"role": "user", "content": q},
                             {"role": "assistant", "content": a, "reasoning_content": r}]}
    if kind == 2:                                   # multi-turn
        q2, a2, r2 = _sum(rng)
        return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a},
                             {"role": "user", "content": "And " + q2[0].lower() + q2[1:]},
                             {"role": "assistant", "content": a2, "reasoning_content": r2}]}
    if kind == 3:                                   # one tool call (arguments as a JSON string)
        x, y = rng.randint(10, 99), rng.randint(10, 99)
        return {"tools": TOOLS, "messages": [
            {"role": "user", "content": f"Use the calculator: {x} * {y}"},
            {"role": "assistant", "content": "", "reasoning_content": "Call the calculator.",
             "tool_calls": [{"id": f"c{i}", "type": "function", "function": {
                 "name": "calculator", "arguments": json.dumps({"expression": f"{x} * {y}"})}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": str(x * y)},
            {"role": "assistant", "content": f"{x} * {y} = {x * y}."}]}
    if kind == 4:                                   # parallel calls (arguments as dicts), system prompt
        c1, c2 = rng.sample(sorted(CAPITALS), 2)
        return {"tools": TOOLS, "messages": [
            {"role": "system", "content": "Answer with the tools."},
            {"role": "user", "content": f"Capitals of {c1} and {c2}?"},
            {"role": "assistant", "content": "Looking both up.", "tool_calls": [
                {"type": "function", "function": {"name": "lookup_capital", "arguments": {"country": c1}}},
                {"type": "function", "function": {"name": "lookup_capital", "arguments": {"country": c2}}}]},
            {"role": "tool", "content": CAPITALS[c1]}, {"role": "tool", "content": CAPITALS[c2]},
            {"role": "assistant", "content": f"{CAPITALS[c1]} and {CAPITALS[c2]}.",
             "reasoning_content": "Both results are in."}]}
    # long: a list of sums to add up (a few thousand tokens)
    nums = [rng.randint(1, 99) for _ in range(rng.randint(100, 500))]
    return {"messages": [{"role": "user", "content": "Add these numbers: " + ", ".join(map(str, nums))},
                         {"role": "assistant", "content": f"The total is {sum(nums)}.",
                          "reasoning_content": "Running total: " + ", ".join(
                              str(sum(nums[:k + 1])) for k in range(len(nums)))}]}


def sharegpt_row(rng: random.Random, i: int) -> dict:
    q, a, r = _sum(rng)
    if i % 2:
        return {"conversations": [{"from": "human", "value": q},
                                  {"from": "gpt", "value": f"<think>\n{r}\n</think>\n\n{a}"}]}
    c = rng.choice(sorted(CAPITALS))
    call = json.dumps({"name": "lookup_capital", "arguments": {"country": c}})
    return {"tools": json.dumps(TOOLS), "conversations": [
        {"from": "system", "value": "You can call functions."},
        {"from": "human", "value": f"What is the capital of {c}?"},
        {"from": "gpt", "value": f"<tool_call>\n{call}\n</tool_call>"},
        {"from": "tool", "value": f"<tool_response>\n{CAPITALS[c]}\n</tool_response>"},
        {"from": "gpt", "value": f"The capital of {c} is {CAPITALS[c]}."}]}


def pair_row(rng: random.Random, i: int) -> dict:
    q, a, _ = _sum(rng)
    return {"instruction": q, "output": a} if i % 2 else {"prompt": q, "response": a}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=2000, help="rows of the chat source (the others: n / 4)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    for name, fn, n in (("chat", chat_row, a.n), ("sharegpt", sharegpt_row, a.n // 4), ("pairs", pair_row, a.n // 4)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for i in range(n):
                fh.write(json.dumps(fn(rng, i), ensure_ascii=False) + "\n")
        print(f"wrote {out / name}.jsonl ({n} rows)")


if __name__ == "__main__":
    main()
