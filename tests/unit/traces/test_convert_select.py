"""Format conversion / style normalization, verification, student NLL masks, selection."""

import asyncio
import json

import pytest

from oellm_autoexp.traces import convert, nll
from oellm_autoexp.traces.select import select
from oellm_autoexp.traces.verify import verify_sample


@pytest.mark.parametrize("text,reasoning,visible,closed", [
    ("<think>a</think>\n\nB", "a", "B", True),
    ("a</think>B", "a", "B", True),                       # opener in the prompt (DeepSeek / Qwen templates)
    ("◁think▷x◁/think▷ y", "x", "y", True),
    ("[THINK]r[/THINK]ans", "r", "ans", True),
    ("<think>never closed", "never closed", "", False),
    ("plain answer", "", "plain answer", True),
])
def test_split_inline_reasoning(text, reasoning, visible, closed):
    assert convert.split_inline_reasoning(text) == (reasoning, visible, closed)


def test_normalize_assistant_style():
    m = convert.normalize_assistant(
        "I am Kimi, a model developed by Moonshot AI. The answer is \\boxed{4}.<|im_end|>\n\n\n\nDone.",
        "Let me think<｜end▁of▁sentence｜>", [{"name": "f", "arguments": '{"x": 1}'}], prompt_text="What is 2+2?")
    assert m["content"] == "The answer is \\boxed{4}.\n\nDone."
    assert m["reasoning_content"] == "Let me think"
    assert m["tool_calls"] == [{"type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}]
    # the prompt asks about the model: the sentence stays
    keep = convert.normalize_assistant("DeepSeek was developed by DeepSeek-AI in Hangzhou.", None, None,
                                       prompt_text="Who developed DeepSeek?")
    assert "DeepSeek" in keep["content"]
    with pytest.raises(convert.Rejected, match="name in answer"):
        convert.normalize_assistant("As shown by OpenAI's GPT-5, ...", None, None, prompt_text="Explain RLHF.")
    with pytest.raises(convert.Rejected):
        convert.normalize_assistant("<think>no answer", None, None)
    with pytest.raises(ValueError):
        convert.normalize_assistant("x", None, [{"name": "f", "arguments": "{bad json"}])
    empty = convert.normalize_assistant("<think>\n\n</think>\n\nHello!", None, None)
    assert empty["reasoning_content"] is None and empty["content"] == "Hello!"
    nothink = convert.normalize_assistant("Hi", "r", None, mode="nothink")
    assert nothink["reasoning_content"] is None


def test_to_sft_row_is_builder_input(tmp_path):
    rec = {"id": "m:1|tA|0", "item_id": "m:1", "teacher": "tA", "domain": "math", "source": "m",
           "messages": [{"role": "user", "content": "What is 2+2?"}],
           "content": "\\boxed{4}", "reasoning": "2+2=4", "finish_reason": "stop",
           "verify": {"correct": True, "reward": 1.0}, "student_nll": {"mean": 0.5, "tokens": 9}}
    row = convert.to_sft_row(rec)
    assert row["source"] == "traces_tA" and row["meta"]["teacher"] == "tA" and row["meta"]["mode"] == "think"
    assert [m["role"] for m in row["messages"]] == ["user", "assistant"]
    b = convert.builder()
    assert b.to_conversation(row, "auto")[1]["reasoning_content"] == "2+2=4"
    # the SFT builder accepts the file as a source and normalizes every row
    p = tmp_path / "sft.jsonl"
    p.write_text(json.dumps(row) + "\n")
    st = b.normalize_source({"name": "traces", "path": str(p), "format": "messages"}, tmp_path / "out", None)
    assert st["kept"] == 1


def test_verify_sample_kinds():
    ok = asyncio.run(verify_sample({"type": "math", "answer": "4"}, "so \\boxed{4}", "think", "stop"))
    assert ok["correct"] is True and ok["reward"] == 1.0
    bad = asyncio.run(verify_sample({"type": "math", "answer": "4"}, "<think>x</think>\\boxed{5}", None, "stop"))
    assert bad["correct"] is False
    cut = asyncio.run(verify_sample({"type": "ifeval", "constraints": [{"type": "no_commas"}]}, "a b", None, "length"))
    assert cut["correct"] is False
    chat = asyncio.run(verify_sample(None, "Hello there", "r", "stop"))
    assert chat["correct"] is None and chat["acceptable"] is True
    chat_cut = asyncio.run(verify_sample(None, "<think>unfinished", None, "length"))
    assert chat_cut["acceptable"] is False


def test_code_verification_in_sandbox():
    spec = {"type": "code", "mode": "io", "cases": [{"input": "2 3\n", "output": "5\n"}], "timeout_s": 10}
    good = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    try:
        out = asyncio.run(verify_sample(spec, good, "r", "stop", {"backend": "rlimit", "require": []}))
    except Exception as e:  # pragma: no cover - sandbox not available on this host
        pytest.skip(f"sandbox unavailable: {e}")
    if "verifier_error" in out["info"]:
        pytest.skip(f"sandbox unavailable: {out['info']['verifier_error']}")
    assert out["correct"] is True
    out = asyncio.run(verify_sample(spec, good.replace("a + b", "a - b"), "r", "stop", {"backend": "rlimit", "require": []}))
    assert out["correct"] is False


def test_nll_masks_cover_assistant_only(tokenizer_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "It is 4.", "reasoning_content": "add"}]
    ids, mask = nll.tokenize_with_mask(tok, msgs)
    assert ids[0] == tok.bos_token_id and not mask[0]
    text = tok.decode([i for i, m in zip(ids, mask) if m])
    assert "It is 4." in text and "add" in text and "What is" not in text and "sys" not in text
    assert text.rstrip().endswith("<|im_end|>")
    # vLLM prompt_logprobs format -> summary
    plp = [None] + [{str(t): {"logprob": -0.5, "rank": 1}} for t in ids[1:]]

    class FakeClient:
        async def completions(self, prompt, **kw):
            assert kw["prompt_logprobs"] == 0 and kw["max_tokens"] == 1
            return {"choices": [{"prompt_logprobs": plp}]}
    s = asyncio.run(nll.nll_vllm(FakeClient(), ids, mask))
    assert s["tokens"] == sum(mask) and abs(s["mean"] - 0.5) < 1e-9


def _rec(item, teacher, idx, nll_mean, tokens, correct=True, label="medium", text="x"):
    return {"id": f"{item}|{teacher}|{idx}", "item_id": item, "teacher": teacher, "verify": {"correct": correct},
            "student_nll": {"mean": nll_mean, "tokens": tokens, "total_tokens": tokens + 20},
            "difficulty": {"label": label}, "reasoning": text, "content": "ans", "convert_ok": True}


def test_selection_rule():
    recs = [
        _rec("a", "tA", 0, 0.80, 100), _rec("a", "tB", 0, 0.60, 300), _rec("a", "tA", 1, 0.20, 50, correct=False),
        _rec("b", "tA", 0, 0.501, 400), _rec("b", "tB", 0, 0.503, 200),            # tie within 0.01 -> shorter
        _rec("c", "tA", 0, 0.5, 100, label="hard", text="alpha beta gamma delta " * 20),
        _rec("c", "tA", 1, 0.6, 100, label="hard", text="alpha beta gamma delta " * 20),   # same teacher, similar
        _rec("c", "tB", 0, 0.7, 100, label="hard", text="totally different reasoning here " * 20),
        _rec("d", "tA", 0, 0.1, 50000),                                               # over the length cap
        _rec("e", "tA", 0, 0.1, 10) | {"convert_ok": False},
    ]
    sel, st = select(recs, max_tokens=32768)
    got = {(r["item_id"], r["teacher"], r["sample_idx"] if "sample_idx" in r else r["id"].split("|")[2]) for r in sel}
    assert got == {("a", "tB", "0"), ("b", "tB", "0"), ("c", "tA", "0"), ("c", "tB", "0")}
    assert st["rejected_length"] == 1 and st["rejected_convert"] == 1 and st["skipped_similar"] == 1
    assert st["items_without_trace"] == 2
    c = [r for r in sel if r["item_id"] == "c"]
    assert [r["selection"]["rank"] for r in c] == [0, 1]
