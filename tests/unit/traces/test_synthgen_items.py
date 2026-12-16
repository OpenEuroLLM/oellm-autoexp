"""synthgen_items.py: chunked, resumable tool items; resumable longctx fetch; manifest (CPU, no network)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/posttrain/traces/synthgen_items.py"


def _mod():
    spec = importlib.util.spec_from_file_location("synthgen_items", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ITEMS = {"a": {"cmd": ["fc-pool", "--sim", "0"], "n": 5, "seed": 0, "chunks": 1},
         "b": {"cmd": ["sessions"], "n": 7, "seed": 1, "chunks": 3}}


def _fake_runner(calls, fail_at=None):
    def run(cmd, **kw):
        calls.append(cmd)
        if fail_at is not None and len(calls) == fail_at:
            return subprocess.CompletedProcess(cmd, 1, "", "killed")
        n, seed, out = (int(cmd[cmd.index(k) + 1]) if k != "--out" else cmd[cmd.index(k) + 1]
                        for k in ("--n", "--seed", "--out"))
        with open(out, "w") as fh:
            for i in range(n):
                fh.write(json.dumps({"id": f"x/{seed}/{i}"}) + "\n")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def test_chunk_sizes_and_seeds():
    m = _mod()
    assert m.chunk_sizes(12000, 12) == [1000] * 12
    assert m.chunk_sizes(7, 3) == [3, 2, 2]
    assert m.chunk_seed(1, 12, 5) == 1005 and m.chunk_seed(0, 1, 0) == 0


def test_tool_build_resume_and_skip(tmp_path):
    m = _mod()
    calls = []
    try:  # chunk 2 of b fails (a login CPU kill): a is done, b's first chunk is kept
        m.build_tool(str(tmp_path), "py", items=ITEMS, runner=_fake_runner(calls, fail_at=3))
    except RuntimeError:
        pass
    assert (tmp_path / "a.jsonl").exists() and not (tmp_path / "b.jsonl").exists()
    assert (tmp_path / "_parts/b/c000.jsonl").exists()
    calls2 = []
    assert m.build_tool(str(tmp_path), "py", items=ITEMS, runner=_fake_runner(calls2)) == {"a": "kept", "b": "built"}
    assert [c[c.index("--seed") + 1] for c in calls2] == ["1001", "1002"]  # only the missing chunks
    ids = [json.loads(x)["id"] for x in (tmp_path / "b.jsonl").read_text().splitlines()]
    assert len(ids) == 7 == len(set(ids)) and ids[0] == "x/1000/0"
    man = json.loads((tmp_path / "_manifest.json").read_text())["files"]
    assert man["b.jsonl"]["lines"] == 7 and man["b.jsonl"]["chunk_seeds"] == [1000, 1001, 1002]
    calls3 = []
    assert m.build_tool(str(tmp_path), "py", items=ITEMS, runner=_fake_runner(calls3)) == {"a": "kept", "b": "kept"}
    assert calls3 == []


def test_tool_adopts_prebuilt_and_replaces_short(tmp_path):
    m = _mod()
    (tmp_path / "a.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in range(5)))
    (tmp_path / "b.jsonl").write_text(json.dumps({"id": 0}) + "\n")  # short: moved aside, rebuilt
    calls = []
    assert m.build_tool(str(tmp_path), "py", items=ITEMS, runner=_fake_runner(calls)) == {"a": "kept", "b": "built"}
    man = json.loads((tmp_path / "_manifest.json").read_text())["files"]
    assert man["a.jsonl"]["adopted"] is True and man["b.jsonl"]["adopted"] is False
    assert len(list((tmp_path / "_old").iterdir())) == 1


def test_longctx_resume_skips_seen_and_cuts_torn_line(tmp_path):
    m = _mod()
    store = m.LocalStore(tmp_path)
    part = tmp_path / "longctx_docs.jsonl.part"
    part.write_text(json.dumps({"id": "d0"}) + "\n" + json.dumps({"id": "d1"}) + "\n" + '{"id": "d2", "te')
    seen_by_fetch = []

    def fetch(lang, n, *args, skip_ids=None, **kw):
        seen_by_fetch.append(set(skip_ids))
        k = 0
        for i in range(100):
            if f"d{i}" in skip_ids:
                continue
            yield {"id": f"d{i}", "text": "t", "token_count": 9000}
            k += 1
            if k >= n:
                return

    assert m.build_longctx(store, {"n": 5}, fetch=fetch) == "built"
    assert seen_by_fetch == [{"d0", "d1"}]
    ids = [json.loads(x)["id"] for x in (tmp_path / "longctx_docs.jsonl").read_text().splitlines()]
    assert ids == ["d0", "d1", "d2", "d3", "d4"]
    man = json.loads((tmp_path / "_manifest.json").read_text())["files"]["longctx_docs.jsonl"]
    assert man["lines"] == 5 and man["repo"] == "HuggingFaceFW/finepdfs-edu" and man["revision"]
    assert m.build_longctx(store, {"n": 5}, fetch=fetch) == "kept"


def test_remote_info_script_runs_standalone(tmp_path):
    m = _mod()
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"id": "a"}) + "\n" + '{"id": "b"')
    out = subprocess.run([sys.executable, "-", str(f), "1"], input=m._REMOTE_INFO, capture_output=True, text=True,
                         check=True).stdout
    info = json.loads(out)
    assert info["lines"] == 1 and info["ids"] == ["a"]
