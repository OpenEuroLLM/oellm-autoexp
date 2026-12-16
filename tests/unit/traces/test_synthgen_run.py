"""synthgen_run.py: placement guard, yield conditions, plan -> client commands (CPU, no pool, no server)."""

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/posttrain/traces/synthgen_run.py"


def _mod():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("synthgen_run", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pool(tmp_path):
    p = tmp_path / "pool"
    (p / "hosts/host003/control").mkdir(parents=True)
    (p / "runs").mkdir()
    (p / "exclude_nodes").write_text("as07r5b03\nas07r5b09, as07r5b11\n")
    (p / "hosts/host003/exclude_nodes").write_text("# 2026-12-14 as01r1b01 no longer in the allocation\nas07r1b14\n")
    (p / "hosts/host003/dead_nodes").write_text("as07r5b14\n")
    return p


def _run(p, rid, prio, age_s, **files):
    rd = p / "runs" / rid
    rd.mkdir()
    (rd / "run.json").write_text(json.dumps({"rid": rid, "priority": prio, "name": rid,
                                             "submitted_ts": time.time() - age_s}))
    for name, text in files.items():
        (rd / name).write_text(text)


def test_placement_guard(tmp_path):
    m = _mod()
    p = _pool(tmp_path)
    ex = m.excluded_nodes(p, "host003")
    assert ex == {"as07r5b03", "as07r5b09", "as07r5b11", "as07r1b14", "as07r5b14"}
    assert m.placement_ok(["as07r5b03", "as07r5b14"], ex) == []
    assert m.placement_ok(["as07r5b03", "as01r2b07"], ex) == ["as01r2b07"]


def test_yield_on_waiting_main_run(tmp_path):
    m = _mod()
    p = _pool(tmp_path)
    _run(p, "e.0001", 5, 10)                         # ourselves
    _run(p, "e.0002", 60, 999)                        # an eval waiting: not a reason
    _run(p, "e.0003", 150, 30)                        # main run queued 30 s: pool still placing it
    _run(p, "e.0004", 150, 999, rc="0 cancelled\n")   # ended
    _run(p, "e.0005", 150, 999, assigned="host003\n")  # placed
    assert m.yield_reasons(p, "host003", "e.0001", 100, 120) == []
    _run(p, "e.0006", 1000, 300)                      # main restart waiting 5 min for nodes
    why = m.yield_reasons(p, "host003", "e.0001", 100, 120)
    assert len(why) == 1 and "e.0006" in why[0]


def test_yield_on_markers(tmp_path):
    m = _mod()
    p = _pool(tmp_path)
    _run(p, "e.0001", 5, 10, preempt="x\n")
    (p / "hosts/host003/control/freeze").write_text("")
    assert m.yield_reasons(p, "host003", "e.0001", 100, 120) == ["preempt", "host control freeze"]


def test_plan_commands(tmp_path):
    m = _mod()
    plan, tasks = m.load_plan(str(ROOT / "config/posttrain/traces/synthgen_tranche1.yaml"), "A")
    plan["out_root"] = str(tmp_path)
    conc = m.split_concurrency(tasks, 384)
    assert sum(conc.values()) <= 384 and min(conc.values()) >= 4
    lv = next(t for t in tasks if t["name"] == "levels")
    argv = m.task_argv(plan, lv, "http://h:8200", conc["levels"], 10, "ds41flash", 0)
    kw = json.loads(argv[argv.index("--kwargs") + 1])
    assert [a["name"] for a in kw["arms"]] == ["medium", "high"]        # no "low" level
    assert argv[argv.index("--items") + 1].endswith("items_v0/levels.jsonl")
    _, b = m.load_plan(str(ROOT / "config/posttrain/traces/synthgen_tranche1.yaml"), "B")
    fc = next(t for t in b if t["gen"] == "fc")
    argv = m.task_argv(plan, fc, "http://h:8200", 64, 7, "ds41flash", 0)
    assert argv[argv.index("--limit") + 1] == "7" and "ds41flash=http://h:8200/v1" in argv
    # resume: the remaining count comes from the distinct ids already written
    out = m.out_path(plan, lv)
    out.parent.mkdir(parents=True)
    out.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "a"}\n{"id": "c", "trunc')
    assert m.count_records(out) == 2


def test_wrap_guard(tmp_path, monkeypatch):
    m = _mod()
    p = _pool(tmp_path)
    _run(p, "e.0001", 5, 10)
    monkeypatch.setenv("AUTOEXP_POOL_DIR", str(p))
    monkeypatch.setenv("AUTOEXP_POOL_HOST", "host003")
    monkeypatch.setenv("AUTOEXP_RUN_ID", "e.0001")
    flag = tmp_path / "ran"
    touch = [sys.executable, "-c", f"open({str(flag)!r}, 'w').close(); raise SystemExit(7)"]
    monkeypatch.setattr(m.pt, "pool_nodes", lambda: (["as07r5b03", "as01r2b07"], 0))
    assert m.main(["--wrap", "--", *touch]) == 0 and not flag.exists()     # spill-over: never started
    monkeypatch.setattr(m.pt, "pool_nodes", lambda: (["as07r5b03", "as07r5b09"], 0))
    assert m.main(["--wrap", "--", *touch]) == 7 and flag.exists()          # excluded nodes: runs, rc passed on
    import threading                                                         # yield while running
    m.STOP.clear()
    m.STOP_WHY.clear()
    t0 = time.time()
    threading.Timer(0.5, lambda: (p / "runs/e.0001/stop").write_text("")).start()
    assert m.guard_wrap([sys.executable, "-c", "import time; time.sleep(60)"], poll_s=0.2) == 0
    assert time.time() - t0 < 30 and m.STOP_WHY and "stop" in m.STOP_WHY[0]


def test_allocation_end(monkeypatch):
    m = _mod()
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert m.allocation_end_ts() is None

    class R:
        stdout = "2026-12-16T16:24:00\n"
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: R())
    import datetime
    assert m.allocation_end_ts("123") == datetime.datetime(2026, 12, 16, 16, 24).timestamp()
    R.stdout = "N/A\n"
    assert m.allocation_end_ts("123") is None


def test_placement_modes(tmp_path):
    """excluded_only (default): healthy nodes refused; yield_only: healthy nodes allowed, but no start while any
    priority >= 100 run is queued (no wait threshold), on host control markers or our own stop marker."""
    m = _mod()
    p = _pool(tmp_path)
    _run(p, "e.0001", 5, 10)
    healthy = ["as01r2b07", "as01r2b08"]
    assert "main run may need" in m.start_check("excluded_only", healthy, p, "host003", "e.0001", 100, 120)[0]
    assert m.start_check("yield_only", healthy, p, "host003", "e.0001", 100, 120) == []
    assert m.start_check("excluded_only", ["as07r5b03", "as07r5b09"], p, "host003", "e.0001", 100, 120) == []
    _run(p, "e.0002", 150, 5)                        # main run queued 5 s: excluded_only waits 120 s, yield_only not
    assert m.start_check("excluded_only", ["as07r5b03"], p, "host003", "e.0001", 100, 120) == []
    why = m.start_check("yield_only", healthy, p, "host003", "e.0001", 100, 120)
    assert len(why) == 1 and "e.0002" in why[0]
    (p / "runs/e.0002/assigned").write_text("host003\n")
    assert m.start_check("yield_only", healthy, p, "host003", "e.0001", 100, 120) == []
    for marker in ("exit", "signal", "freeze"):                  # host handover / resize
        (p / "hosts/host003/control" / marker).write_text("")
        assert m.start_check("yield_only", healthy, p, "host003", "e.0001", 100, 120) == [f"host control {marker}"]
        (p / "hosts/host003/control" / marker).unlink()
    assert m.start_check("bogus", healthy, p, "host003", "e.0001", 100, 120)[0].startswith("unknown placement")
    # while running both modes yield the same way (watcher -> yield_reasons): a main run waiting > 120 s
    _run(p, "e.0003", 150, 300)
    assert any("e.0003" in w for w in m.yield_reasons(p, "host003", "e.0001", 100, 120))


def test_wrap_and_run_placement_flag(tmp_path, monkeypatch):
    m = _mod()
    p = _pool(tmp_path)
    _run(p, "e.0001", 5, 10)
    monkeypatch.setenv("AUTOEXP_POOL_DIR", str(p))
    monkeypatch.setenv("AUTOEXP_POOL_HOST", "host003")
    monkeypatch.setenv("AUTOEXP_RUN_ID", "e.0001")
    monkeypatch.setattr(m.pt, "pool_nodes", lambda: (["as01r2b07", "as01r2b08"], 0))     # healthy nodes
    flag = tmp_path / "ran"
    touch = [sys.executable, "-c", f"open({str(flag)!r}, 'w').close()"]
    assert m.main(["--wrap", "--", *touch]) == 0 and not flag.exists()                    # default: refused
    assert m.main(["--wrap", "--placement", "yield_only", "--", *touch]) == 0 and flag.exists()
    flag.unlink()
    assert m.main(["--wrap", "--placement=bogus", "--", *touch]) == 2 and not flag.exists()
    _run(p, "e.0009", 200, 1)                                                              # a main run just queued
    assert m.main(["--wrap", "--placement", "yield_only", "--", *touch]) == 0 and not flag.exists()
    # the generation driver: same modes; refused placements start nothing (no server: pool_teacher untouched)
    plan = str(ROOT / "config/posttrain/traces/synthgen_tranche1.yaml")
    started = []
    monkeypatch.setattr(m.pt, "teacher_serve", lambda *a, **k: started.append(1) or {})
    assert m.main(["--plan", plan, "--part", "A", "--state-dir", str(tmp_path / "st")]) == 0 and not started
    assert m.main(["--plan", plan, "--part", "A", "--placement", "yield_only",
                   "--state-dir", str(tmp_path / "st")]) == 0 and not started   # e.0009 still queued
