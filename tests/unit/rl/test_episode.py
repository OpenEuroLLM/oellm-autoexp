"""Tool-call parsing and the multi-turn runner with the fake ChatML interface."""

import asyncio
import json

import pytest

from oellm_autoexp.rl.chat import render_chatml, system_with_tools
from oellm_autoexp.rl.episode import (
    EpisodeConfig,
    EpisodeRunner,
    PrefixMismatch,
    _merged_fields,
    parse_tool_calls,
    rollout_fields,
)
from oellm_autoexp.rl.testing import FakeChatMLInterface, LLMChatMessage, ToyTokenizer, scripted_policy
from oellm_autoexp.rl.tools import ToolContext, build_toolset

TOK = ToyTokenizer()


def tc(name, **args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


# ----------------------------------------------------------------------------- parsing


def test_parse_valid_and_thinking():
    text = f"<think>\nmaybe {tc('ignored_in_thinking')}\n</think>\n\nLet me look.\n" + \
        tc("read_file", path="a.txt") + "\n" + tc("list_dir")
    calls, visible, closed = parse_tool_calls(text)
    assert closed and [c.name for c in calls] == ["read_file", "list_dir"]
    assert calls[0].arguments == {"path": "a.txt"} and calls[1].arguments == {}
    assert visible.startswith("Let me look.")


@pytest.mark.parametrize("body,ok,args", [
    ('{"name": "f", "arguments": {"x": 1,}}', True, {"x": 1}),  # trailing comma
    ("{'name': 'f', 'arguments': {'x': True}}", True, {"x": True}),  # python literal
    ('```json\n{"name": "f", "arguments": {}}\n```', True, {}),  # fenced
    ('{"name": "f", "arguments": "{\\"x\\": 2}"}', True, {"x": 2}),  # string-encoded args
    ('{"name": "f", "arguments": [1]}', False, None),
    ('{"arguments": {}}', False, None),
    ('{"name": "f", "arguments": {"x": }', False, None),
    ("[1, 2]", False, None),
])
def test_parse_lenient_and_errors(body, ok, args):
    calls, _, _ = parse_tool_calls(f"<tool_call>\n{body}\n</tool_call>")
    assert len(calls) == 1 and calls[0].ok is ok
    if ok:
        assert calls[0].arguments == args
    else:
        assert calls[0].error


def test_parse_unterminated_unclosed_think_and_limit():
    calls, _, _ = parse_tool_calls('done <tool_call>\n{"name": "f"')
    assert len(calls) == 1 and "unterminated" in calls[0].error
    calls, visible, closed = parse_tool_calls("<think>\nstill thinking " + tc("f"))
    assert calls == [] and visible == "" and not closed
    calls, _, _ = parse_tool_calls("".join(tc("f", i=i) for i in range(5)), max_calls=3)
    assert [c.ok for c in calls] == [True, True, True, False, False]


# ----------------------------------------------------------------------------- runner


def _prompt(tool_names=("read_file", "write_file")):
    ts = build_toolset(list(tool_names))
    return ts, [LLMChatMessage(role="system", content=system_with_tools("Be helpful.", ts.schemas())),
                LLMChatMessage(role="user", content="Copy a.txt to b.txt, then say done.")]


def _run(policy, workspace, config=None, tool_names=("read_file", "write_file")):
    ts, messages = _prompt(tool_names)
    iface = FakeChatMLInterface(policy=policy)
    ctx = ToolContext(workspace=workspace)
    runner = EpisodeRunner(EpisodeConfig.from_dict(config or {}))
    trace = asyncio.run(runner.run(iface, messages, ts, ctx, {"max_tokens": 4096}))
    return trace, iface, ctx


THREE_TURNS = [
    "<think>\nread first\n</think>\n\n" + tc("read_file", path="a.txt"),
    "<think>\nnow write\n</think>\n\n" + tc("write_file", path="b.txt", content="hello") +
    "\n<tool_call>\nnot json\n</tool_call>",
    "<think>\nok\n</think>\n\nDone. <answer>copied</answer>",
]


def test_runner_multi_turn_end_state_and_conversation(workspace):
    workspace.write_files({"a.txt": "hello"})
    trace, iface, ctx = _run(scripted_policy(THREE_TURNS), workspace)
    assert trace.stop_reason == "answer" and len(trace.responses) == 3
    assert (workspace.root / "b.txt").read_text() == "hello"
    assert trace.final_text == "Done. <answer>copied</answer>"
    assert trace.n_tool_calls == 3 and trace.n_invalid_calls == 1
    roles = [m.role for m in trace.conversation]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "tool", "assistant"]
    tool_turns = [m.content for m in trace.conversation if m.role == "tool"]
    assert tool_turns[0].startswith("<tool_response>\n") and "hello" in tool_turns[0]
    assert tool_turns[0].endswith("\n</tool_response>")
    assert "Created /workspace/b.txt" in tool_turns[1]
    assert "invalid JSON in tool call" in tool_turns[2]
    # the third request's prompt is exactly the rendered conversation so far
    rendered = render_chatml(iface.requests[2].prompt)
    assert rendered.count("<|im_start|>tool\n<tool_response>") == 3
    assert "<|im_start|>system\nBe helpful.\n\n<tools>\n{\"type\": \"function\"" in rendered
    assert rendered.endswith("</tool_response><|im_end|>\n<|im_start|>assistant\n")


def _check_alignment(fields, responses):
    """Replicates Megatron rl_utils.align_unpacked_inference_logprobs + loss masking."""
    for traj, mask, lps in zip(fields["trajectory"], fields["generation_mask"], fields["logprobs"]):
        assert len(traj) == len(mask)
        first = mask.index(True)
        placed = {first + j: lp for j, lp in enumerate(lps)}  # position of predicted token
        for pos, m in enumerate(mask):
            if m:
                # FakeChatMLInterface: logprob of the token at position p is -1e-3 * p
                assert placed[pos] == pytest.approx(-1e-3 * pos)
        assert len(lps) == len(traj) - first


def test_rollout_fields_per_turn(workspace):
    workspace.write_files({"a.txt": "hello"})
    trace, iface, _ = _run(scripted_policy(THREE_TURNS), workspace)
    f = rollout_fields(trace.responses, "per_turn")
    assert len(f["trajectory"]) == 3
    for k, (r, traj, mask) in enumerate(zip(trace.responses, f["trajectory"], f["generation_mask"])):
        assert traj == r.token_ids
        assert sum(mask) == len(r.token_ids) - r.prompt_length == len(f["logprobs"][k])
        assert not any(mask[: r.prompt_length]) and all(mask[r.prompt_length:])
        gen_text = TOK.decode([t for t, m in zip(traj, mask) if m])
        assert gen_text == THREE_TURNS[k] + "<|im_end|>"
        # the prompt (not trained) contains template + tool responses only
        assert "<tool_response>" not in gen_text
    # turn k+1 re-encodes turn k (Megatron's re-encoded multi-turn layout)
    assert f["trajectory"][1][: len(f["trajectory"][0])] == f["trajectory"][0]
    assert f["policy_epoch"] == [[(0, 0)]] * 3 and f["num_evictions"] == [0, 0, 0]
    _check_alignment(f, trace.responses)


def test_rollout_fields_merged(workspace):
    workspace.write_files({"a.txt": "hello"})
    trace, _, _ = _run(scripted_policy(THREE_TURNS), workspace)
    f = rollout_fields(trace.responses, "merged")
    assert len(f["trajectory"]) == 1 and f["trajectory"][0] == trace.responses[-1].token_ids
    mask = f["generation_mask"][0]
    gen = TOK.decode([t for t, m in zip(f["trajectory"][0], mask) if m])
    assert gen == "<|im_end|>".join(THREE_TURNS) + "<|im_end|>"
    assert sum(mask) == sum(len(r.token_ids) - r.prompt_length for r in trace.responses)
    _check_alignment(f, trace.responses)
    # eod == turn end token -> Megatron's one-eod-per-row rule would fail: refused
    with pytest.raises(PrefixMismatch):
        _merged_fields(trace.responses, eod_token_id=TOK.eod)
    fallback = rollout_fields(trace.responses, "merged", eod_token_id=TOK.eod)
    assert len(fallback["trajectory"]) == 3


def test_merged_falls_back_on_non_append_only_history(workspace):
    workspace.write_files({"a.txt": "hello"})
    trace, _, _ = _run(scripted_policy(THREE_TURNS), workspace)
    r1 = trace.responses[1]
    r1.token_ids = r1.token_ids[:5] + [999] + r1.token_ids[6:]  # history re-rendered differently
    assert len(rollout_fields(trace.responses, "merged")["trajectory"]) == 3


def test_max_turns_and_length_and_context(workspace):
    workspace.write_files({"a.txt": "x"})
    loop = scripted_policy([tc("read_file", path="a.txt")])
    trace, _, _ = _run(loop, workspace, {"max_turns": 3})
    assert trace.stop_reason == "max_turns" and len(trace.responses) == 3
    assert trace.turns[-1].results == []  # last call never executed
    assert trace.conversation[-1].role == "assistant"

    trace, _, _ = _run(lambda conv, i: "<think>\n" + "x" * 500, workspace,
                       {"max_tokens_per_turn": 100, "min_turn_tokens": 8})
    assert trace.stop_reason == "length" and trace.responses[0].finish_reason == "length"
    assert len(trace.responses[0].token_ids) - trace.responses[0].prompt_length == 100
    assert not trace.think_closed

    first_len = None

    def grow(conv, i):
        return tc("read_file", path="a.txt")

    trace, iface, _ = _run(grow, workspace, {"max_context_tokens": 1400, "min_turn_tokens": 200,
                                            "max_turns": 50})
    assert trace.stop_reason == "context"
    for req, resp in zip(iface.requests, trace.responses):
        assert len(resp.token_ids) <= 1400
        first_len = first_len or len(resp.token_ids)
    assert len(trace.responses) > 1


def test_fatal_tool_ends_episode(workspace):
    from oellm_autoexp.rl.tools import Tool

    def boom(ctx, args):
        ctx.fatal = "quota"
        return "over quota"

    ts = build_toolset([])
    ts.tools["boom"] = Tool("boom", "", {"type": "object", "properties": {}}, boom)
    iface = FakeChatMLInterface(policy=scripted_policy([tc("boom") + tc("boom"), "never"]))
    ctx = ToolContext(workspace=workspace)
    trace = asyncio.run(EpisodeRunner().run(iface, "go", ts, ctx, {"max_tokens": 1000}))
    assert trace.stop_reason == "fatal" and len(trace.responses) == 1
    assert "episode terminated" in trace.turns[0].results[1].content
    assert [m.role for m in trace.conversation] == ["user", "assistant", "tool", "tool"]


def test_user_role_layout(workspace):
    workspace.write_files({"a.txt": "hello"})
    trace, iface, _ = _run(scripted_policy(THREE_TURNS), workspace, {"tool_role": "user"})
    roles = [m.role for m in trace.conversation]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user", "assistant"]
    assert trace.conversation[5].content.count("<tool_response>") == 2
