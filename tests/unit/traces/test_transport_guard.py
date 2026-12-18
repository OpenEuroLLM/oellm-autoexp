"""TransportGuard: records of items whose requests never got a reply are not persisted (the resume would skip
them for good), and a client exits once the server stops replying (2026-12-18 smoke: the test endpoint went
down and every in-flight item of every task was written as an exception record within ~30 s)."""

import asyncio

import pytest

from oellm_autoexp.traces.client import TransportGuard, is_transport_failure
from oellm_autoexp.traces.synth.common import run_items

DEAD = "request failed after 5 attempts: ConnectError('All connection attempts failed')"


def test_transport_failure_shapes():
    # synth_data record (meta.error), sessfam / tool_traces records (top-level error, str or repr)
    assert is_transport_failure({"gen": "error", "drop": ["exception:RuntimeError"], "meta": {"error": DEAD}})
    assert is_transport_failure({"error": f"RuntimeError({DEAD!r})", "drop_reasons": ["exception"]})
    assert is_transport_failure({"error": "JudgeError('judge request failed after 3 attempts: timeout')"})
    # item-caused failures stay recorded
    assert not is_transport_failure({"error": "KeyError('answer')", "drop_reasons": ["exception"]})
    assert not is_transport_failure({"keep": False, "drop": ["if_failed"], "meta": {}})
    assert not is_transport_failure({"keep": True, "meta": None})


def test_guard_drops_transport_records_and_resets():
    got, exits = [], []
    g = TransportGuard(got.append, max_consecutive=3, exit_fn=exits.append)
    g({"id": "a", "keep": True})
    g({"id": "b", "error": DEAD})
    g({"id": "c", "error": DEAD})
    g({"id": "d", "keep": False, "drop": ["if_failed"]})     # a reply: the streak resets
    g({"id": "e", "error": DEAD})
    g({"id": "f", "error": DEAD})
    assert [r["id"] for r in got] == ["a", "d"]
    assert exits == [] and g.dropped == 4


def test_guard_exits_when_the_server_is_gone():
    exits = []
    g = TransportGuard(lambda r: None, max_consecutive=2, exit_code=75, exit_fn=exits.append)
    g({"error": DEAD})
    g({"error": DEAD})
    assert exits == [75]


def test_run_items_with_guard_records_only_item_failures():
    got = []

    async def fn(it):
        if it["id"] == "dead":
            raise RuntimeError(DEAD)
        if it["id"] == "bad":
            raise KeyError("answer")
        return {"id": it["id"], "keep": True}

    g = TransportGuard(got.append, max_consecutive=0)            # 0 = never exit
    items = [{"id": "ok"}, {"id": "dead"}, {"id": "bad"}]
    asyncio.run(run_items(items, None, set(), 1, g, fn))
    assert sorted(r["id"] for r in got) == ["bad", "ok"]


@pytest.mark.parametrize("env,want", [("5", 5), ("0", 0)])
def test_threshold_from_env(monkeypatch, env, want):
    monkeypatch.setenv("OELLM_TRANSPORT_ABORT", env)
    assert TransportGuard(lambda r: None).max_consecutive == want


def _dead_client():
    """An OpenAIClient whose server refuses every connection (no retry wait)."""
    from oellm_autoexp.traces.client import OpenAIClient

    c = OpenAIClient(["http://127.0.0.1:9/v1"], "m", max_retries=1)

    async def refuse(ep, path, payload):
        raise ConnectionRefusedError("refused")

    c._post = refuse
    return c


def test_a_swallowed_request_failure_still_taints_the_dropped_record(monkeypatch):
    """Generators turn a failed request into a drop (Reply.error -> design_invalid:request / request_error): the
    record shows no error text, the item scope does (12-18 smoke: sess_* 'design_invalid:request' when the
    endpoint went down)."""
    from oellm_autoexp.traces.synth.common import Teacher, gather_limited

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    teacher = Teacher(_dead_client())
    got = []
    g = TransportGuard(got.append, max_consecutive=0)

    async def item(i):
        if i == "dead":
            rep = await teacher.ask([{"role": "user", "content": "x"}])
            assert rep.error                                   # swallowed by the generator
            rec = {"id": i, "keep": False, "drop_reasons": ["design_invalid:request"]}
        else:
            rec = {"id": i, "keep": False, "drop_reasons": ["if_failed"]}   # a reply, legitimately dropped
        g(rec)

    asyncio.run(gather_limited([item("dead"), item("ok")], 2))
    assert [r["id"] for r in got] == ["ok"]


def test_a_kept_record_is_written_despite_a_failed_request(monkeypatch):
    from oellm_autoexp.traces.client import item_scope, mark_transport_failure

    got = []
    g = TransportGuard(got.append, max_consecutive=0)

    async def item():
        item_scope()
        mark_transport_failure()
        g({"id": "k", "keep": True})
        g({"id": "d", "keep": False, "drop": ["x"]})

    asyncio.run(item())
    assert [r["id"] for r in got] == ["k"]
