"""Determinism contract (synthgen_unification.md §4): selection, task seeds, request seeds."""

import json
import random
import subprocess
import sys

from synthgen_helpers import ROOT, write_client_config

from oellm_autoexp.synthgen import seeds


def _items(n=200):
    return [{"id": f"i{k}", "language": "de" if k % 4 == 0 else "en"} for k in range(n)]


def test_selection_is_order_independent():
    a = _items()
    b = list(reversed(a))
    random.Random(3).shuffle(b)
    sa = [it["id"] for it in seeds.select_items(a, seed=7, source="s", n=50)]
    sb = [it["id"] for it in seeds.select_items(b, seed=7, source="s", n=50)]
    assert sa == sb and len(set(sa)) == 50
    # adding an item changes the selection by at most that item
    sc = [it["id"] for it in seeds.select_items(a + [{"id": "new"}], seed=7, source="s", n=50)]
    assert len(set(sa) - set(sc)) <= 1
    assert sa != [it["id"] for it in seeds.select_items(a, seed=8, source="s", n=50)]
    # the source name salts the rank
    assert sa != [it["id"] for it in seeds.select_items(a, seed=7, source="t", n=50)]


def test_weighted_selection_respects_weights():
    a = _items(4000)
    sel = seeds.select_items(a, seed=1, source="s", n=400, weights={"de": 4.0, "*": 1.0})
    de = sum(it["language"] == "de" for it in sel) / len(sel)
    assert 0.45 < de < 0.7          # 1/4 of the pool at weight 4 vs 3/4 at weight 1 -> 4/7 = 0.57
    assert not any(it["language"] == "de" for it in seeds.select_items(a, seed=1, source="s", weights={"de": 0}))
    shuffled = list(a)
    random.Random(0).shuffle(shuffled)
    assert [i["id"] for i in sel] == [i["id"] for i in seeds.select_items(shuffled, seed=1, source="s", n=400,
                                                                         weights={"de": 4.0, "*": 1.0})]


def test_task_and_request_seeds():
    assert seeds.task_seed(0, "a") == seeds.task_seed(0, "a") != seeds.task_seed(0, "b")
    assert seeds.task_seed(0, "a", explicit=5) == 5
    r = seeds.request_seed(3, "item", "assistant", 0)
    assert r == seeds.request_seed(3, "item", "assistant", 0)
    assert r != seeds.request_seed(4, "item", "assistant", 0) and r != seeds.request_seed(3, "item", "assistant", 1)
    assert 0 <= r < seeds.SEED_MAX


def test_synth_data_seed_reaches_the_teacher(tmp_path, fake_server):
    """Defect §2.4: --seed salts the per-request seeds (seed 0 = the pre-unification requests)."""
    srv, url = fake_server(lambda body: {"content": "A short, plain answer to the question.", "reasoning": ""})
    cc = write_client_config(tmp_path / "c.yaml", url)
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps({"id": f"p{k}", "prompt": "Please explain how a bicycle gear works in "
                                         "simple words for a child."}) + "\n" for k in range(3)))
    logs = {}
    for seed in (0, 0, 5):
        out = tmp_path / f"o{seed}_{len(logs)}.jsonl"
        n0 = len(srv.requests_log)
        r = subprocess.run([sys.executable, str(ROOT / "scripts/posttrain/traces/synth_data.py"), "run", "--config",
                            str(cc), "--teacher", "fake", "--aux-teacher", "fake_nothink", "--gen", "nothink",
                            "--items", str(items), "--n", "3", "--seed", str(seed), "--out", str(out),
                            "--kwargs", '{"augment_frac": 0}'], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-1500:]
        logs.setdefault(seed, []).append(sorted(b["seed"] for b in srv.requests_log[n0:]))
    assert logs[0][0] == logs[0][1] and logs[0][0]
    assert logs[5][0] != logs[0][0]
    from oellm_autoexp.traces.schema import stable_hash

    assert stable_hash(0, "assistant", "p0", "nothink") % (2 ** 31 - 1) in logs[0][0]
