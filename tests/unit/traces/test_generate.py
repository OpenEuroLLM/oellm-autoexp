"""Adaptive generation with mock teachers, resume, queue, difficulty, agentic episodes."""

import asyncio
import json
import re

from oellm_autoexp.traces import difficulty
from oellm_autoexp.traces.agentic import render_assistant, run_agentic, to_openai_messages
from oellm_autoexp.traces.generate import (Generator, ItemState, SamplingPolicy, TeacherConfig, collect_records,
                                           plan_round, shard_pool)
from oellm_autoexp.traces.schema import PoolItem
from oellm_autoexp.traces.workqueue import ShardQueue


def _items():
    def math(i, ans, label):
        it = PoolItem(id=f"m:{i}", source="m", domain="math", prompt=f"Q{i}: what is {ans}?",
                      verifier={"type": "math", "answer": str(ans)})
        if label:
            it.meta["difficulty"] = {"label": label}
        return it
    return [math(0, 4, "easy"), math(1, 9, "hard"), math(2, 16, "unsolved"),
            PoolItem(id="c:0", source="c", domain="chat", prompt="Tell me a joke.")]


def _policy_for(correct_rate):
    """Teacher answers correctly for problem ids in `correct_rate` ({id: always|never|alternate})."""
    counter = {}

    def policy(messages, n, sampling, tools):
        text = messages[-1]["content"]
        m = re.match(r"Q(\d+): what is (\d+)\?", text)
        outs = []
        for _ in range(n):
            if not m:
                outs.append({"content": "Why did the chicken cross the road? To get to the other side.",
                             "reasoning": "a joke"})
                continue
            qid, ans = m.group(1), m.group(2)
            k = counter[qid] = counter.get(qid, 0) + 1
            mode = correct_rate.get(qid, "always")
            ok = mode == "always" or (mode == "alternate" and k % 2 == 0)
            outs.append({"content": f"The answer is \\boxed{{{ans if ok else 0}}}.", "reasoning": "think"})
        return outs
    return policy


def test_plan_round_budgets():
    pol = SamplingPolicy()
    easy, hard, chat = _items()[0], _items()[1], _items()[3]
    assert plan_round(easy, ItemState(), pol) == 2
    assert plan_round(easy, ItemState(total=2, correct=0), pol) == 0      # budget 2 spent
    assert plan_round(hard, ItemState(total=2, correct=1), pol) == 2      # target 2
    assert plan_round(hard, ItemState(total=6, correct=1), pol) == 2
    assert plan_round(hard, ItemState(total=8, correct=1), pol) == 0
    assert plan_round(hard, ItemState(total=4, correct=2), pol) == 0      # enough correct
    assert plan_round(chat, ItemState(), pol) == 1 and plan_round(chat, ItemState(total=1), pol) == 0
    fixed = SamplingPolicy.fixed(4)
    assert plan_round(easy, ItemState(total=0, correct=0), fixed) == 4
    assert plan_round(easy, ItemState(total=4, correct=4), fixed) == 0


def test_adaptive_generation_resume_and_queue(tmp_path, mock_client_cls):
    work = tmp_path / "w"
    names = shard_pool(_items(), work, 1)
    t = TeacherConfig(name="tA", model="m", base_urls=["http://x"], repo="org/A", revision="abc")
    client = mock_client_cls(_policy_for({"1": "alternate", "2": "never"}))
    gen = Generator(work, [t], SamplingPolicy(), clients={"tA": client})
    q = ShardQueue(work / "queue_tA")
    assert q.init(names) == 1
    done = asyncio.run(gen.run_queue(q))
    assert done[0]["items"] == 4 and q.status()["done"] == 1
    recs = collect_records(work)
    by = {}
    for r in recs:
        by.setdefault(r["item_id"], []).append(r)
    assert len(by["m:0"]) == 2 and all(r["verify"]["correct"] for r in by["m:0"])   # easy: one round of 2
    # hard: rounds of 2 until 2 correct (alternating -> 1 correct per round) => 4 samples
    assert len(by["m:1"]) == 4 and sum(r["verify"]["correct"] for r in by["m:1"]) == 2
    assert len(by["m:2"]) == 12 and not any(r["verify"]["correct"] for r in by["m:2"])  # unsolved budget
    assert len(by["c:0"]) == 1 and by["c:0"][0]["verify"]["correct"] is None and by["c:0"][0]["verify"]["acceptable"]
    r0 = by["m:0"][0]
    assert r0["repo"] == "org/A" and r0["revision"] == "abc" and r0["sampling"]["seed"] >= 0
    assert r0["messages"][-1]["content"].startswith("Q0") and r0["reasoning"] == "think"
    # resume: re-running does not add samples (every item finished)
    q.init(names, reset=True)
    n_calls = len(client.calls)
    asyncio.run(Generator(work, [t], SamplingPolicy(), clients={"tA": client}).run_queue(q))
    assert len(client.calls) == n_calls and len(collect_records(work)) == len(recs)


def test_second_teacher_continues_and_diversifies(tmp_path, mock_client_cls):
    work = tmp_path / "w"
    items = _items()[1:2]  # hard item
    shard_pool(items, work, 1)
    tA = TeacherConfig(name="tA", model="m", base_urls=["http://x"])
    tB = TeacherConfig(name="tB", model="m", base_urls=["http://y"])
    # teacher A alone: 1 correct of 2, budget limited to 2 for this run
    pol = SamplingPolicy(budget={"hard": 2})
    cA = mock_client_cls(_policy_for({"1": "alternate"}))
    asyncio.run(Generator(work, [tA], pol, clients={"tA": cA}).run_shard("shard_00000"))
    # A and B available: the hard item needs a 2nd correct trace -> B is picked (A already has one)
    cB = mock_client_cls(_policy_for({"1": "always"}))
    gen = Generator(work, [tA, tB], SamplingPolicy(), clients={"tA": cA, "tB": cB})
    asyncio.run(gen.run_shard("shard_00000"))
    recs = collect_records(work)
    assert {r["teacher"] for r in recs} == {"tA", "tB"}
    assert sum(r["verify"]["correct"] for r in recs) == 3  # A: 1, B: 2 (one round of 2)
    assert len(cB.calls) == 1


def test_student_pass_at_k_and_difficulty(tmp_path, mock_client_cls):
    work = tmp_path / "s"
    items = _items()[:3]
    for it in items:
        it.meta.pop("difficulty", None)
    shard_pool(items, work, 2)
    st = TeacherConfig(name="student", model="m", base_urls=["http://s"])
    client = mock_client_cls(_policy_for({"1": "alternate", "2": "never"}))
    gen = Generator(work, [st], SamplingPolicy.fixed(4), clients={"student": client}, records_subdir="student_records")
    asyncio.run(gen.run_shard("shard_00000"))
    asyncio.run(gen.run_shard("shard_00001"))
    agg = difficulty.aggregate(collect_records(work, records_subdir="student_records"))
    assert {k: v["rate"] for k, v in agg.items()} == {"m:0": 1.0, "m:1": 0.5, "m:2": 0.0}
    kept, stats = difficulty.apply(items, agg)
    assert [it.id for it in kept] == ["m:1", "m:2"]
    assert kept[0].meta["difficulty"]["label"] == "medium" and kept[1].meta["difficulty"]["label"] == "unsolved"
    assert abs(difficulty.pass_at_k(4, 2, 1) - 0.5) < 1e-9 and difficulty.pass_at_k(4, 2, 3) == 1.0


def test_queue_lease_requeue(tmp_path):
    q1 = ShardQueue(tmp_path / "q", owner="a", lease_s=5.0)
    q1.init(["s1", "s2"])
    s = q1.claim()
    assert s == "s1"
    q2 = ShardQueue(tmp_path / "q", owner="b", lease_s=5.0)
    import os
    import time
    p = tmp_path / "q" / "running" / "s1@a"
    os.utime(p, (time.time() - 10, time.time() - 10))
    got = {q2.claim(), q2.claim()}
    assert got == {"s1", "s2"}  # the stale claim went back to pending
    q2.finish("s1")
    assert q2.status()["done"] == 1


# ---------------------------------------------------------------- agentic


def test_openai_message_conversion_roundtrip():
    text = render_assistant("Let me look.", "I should list files.", [{"name": "list_dir", "arguments": {"path": "."}}])
    assert text.startswith("<think>\nI should list files.\n</think>\n\nLet me look.\n<tool_call>\n")
    conv = [{"role": "system", "content": "sys\n\n<tools>\n{\"type\": \"function\"}\n</tools>"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": text},
            {"role": "tool", "content": "<tool_response>\na.txt\n</tool_response>"}]
    msgs = to_openai_messages(conv)
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert msgs[2]["tool_calls"][0]["function"] == {"name": "list_dir", "arguments": json.dumps({"path": "."})}
    assert msgs[2]["reasoning_content"] == "I should list files." and msgs[2]["content"] == "Let me look."
    assert msgs[3] == {"role": "tool", "tool_call_id": msgs[2]["tool_calls"][0]["id"], "content": "a.txt"}


def test_agentic_episode_through_rl_runner(tmp_path, mock_client_cls):
    task = {"id": "fs1", "prompt": "Create hello.txt containing 'hi' and tell me when done.",
            "tools": ["write_file", "read_file"],
            "verifier": {"type": "fs_state", "files": {"hello.txt": {"exact": "hi"}}}}

    def policy(messages, n, sampling, tools):
        assert tools and {t["function"]["name"] for t in tools} == {"write_file", "read_file"}
        assert "<tools>" not in messages[0]["content"]  # schemas go native
        if not any(m["role"] == "tool" for m in messages):
            return [{"content": "", "reasoning": "write the file",
                     "tool_calls": [{"id": "x", "name": "write_file",
                                     "arguments": {"path": "hello.txt", "content": "hi"}}],
                     "finish_reason": "tool_calls"}]
        assert messages[-1]["role"] == "tool" and messages[-2]["reasoning_content"] == "write the file"
        return [{"content": "Done: hello.txt contains hi.", "reasoning": "verified"}]
    client = mock_client_cls(policy)
    out = asyncio.run(run_agentic(task, client, sampling={"max_tokens": 512}))
    assert out["verify"]["correct"] is True, out["verify"]
    roles = [m["role"] for m in out["conversation"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert "<tool_call>" in out["conversation"][2]["content"] and out["episode"]["tool_calls"] == 1
    assert out["conversation"][3]["content"].startswith("<tool_response>")
    from oellm_autoexp.traces.convert import record_to_conversation

    msgs = record_to_conversation({"conversation": out["conversation"], "tools": out["tools"]})
    assert msgs[0]["tools"] and json.loads(msgs[0]["tools"])[0]["type"] == "function"
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "write_file"
    assert msgs[2]["reasoning_content"] == "write the file" and msgs[4]["content"].startswith("Done")
    assert msgs[3] == {"role": "tool", "content": out["conversation"][3]["content"][16:-17].strip("\n"),
                       "reasoning_content": None, "tool_calls": None, "tools": None}
