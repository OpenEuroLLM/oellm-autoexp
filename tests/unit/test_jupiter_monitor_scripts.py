import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MONITOR = ROOT / "scripts/korbi/jupiter/jupiter_cluster_monitor.py"


def test_jupiter_monitor_compiles():
    subprocess.run([sys.executable, "-m", "py_compile", str(MONITOR)], check=True)


def test_parse_squeue_and_sacct():
    import importlib.util
    spec = importlib.util.spec_from_file_location("jmon", MONITOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jobs = mod.parse_squeue("3276702|pool_host|RUNNING|4|361392|0:09:38|nid|2027-01-01|01:50:00\n")
    assert jobs == [{"id": "3276702", "name": "pool_host", "state": "RUNNING", "nodes": "4",
                     "priority": "361392", "elapsed": "0:09:38", "reason": "nid",
                     "start": "2027-01-01", "limited_left": "01:50:00"}]
    rows = mod.parse_sacct("3275202|probe|COMPLETED|2027-01-01|2027-01-01|00:12:30|1|jpbo\n")
    assert len(rows) == 1 and rows[0]["state"] == "COMPLETED"


def test_cluster_watch_local_compiles_and_diffs():
    import importlib.util
    watch = ROOT / "scripts/korbi/jupiter/cluster_watch_local.py"
    subprocess.run([sys.executable, "-m", "py_compile", str(watch)], check=True)
    spec = importlib.util.spec_from_file_location("cwatch", watch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = mod._signature("job=1|a|RUNNING|4\n", "pk_synth_running=45\n")
    new = mod._signature("job=1|a|COMPLETED|4\n", "pk_synth_running=0\n")
    changes = mod._diff(old, new)
    assert any("jupiter" in c for c in changes) and any("lumi" in c for c in changes)


def test_cluster_watch_ignores_heartbeat_and_monitor_pids():
    import importlib.util
    watch = ROOT / "scripts/korbi/jupiter/cluster_watch_local.py"
    spec = importlib.util.spec_from_file_location("cwatch2", watch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod._signature("pool=p monitor_age_s=1.0 hosts=host001:idle 123 4,host002:busy run.1 456 4\n"
                       "monitor=111 name\njob=1|a|RUNNING|4\n", "alerts=none\n")
    b = mod._signature("pool=p monitor_age_s=99.0 hosts=host001:idle 123 4,host002:busy run.1 456 4\n"
                       "monitor=222 name\njob=1|a|RUNNING|4\n", "alerts=none\n")
    assert a == b


def test_cluster_watch_includes_quick30_and_smoke():
    import importlib.util
    watch = ROOT / "scripts/korbi/jupiter/cluster_watch_local.py"
    spec = importlib.util.spec_from_file_location("cwatch3", watch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod._signature("job=1|jupiter_pool_quick30_host1|RUNNING|1\nsmoke=ds41_smoke5 summary=no log=no\n", "alerts=none\n")
    b = mod._signature("job=1|jupiter_pool_quick30_host1|PENDING|1\nsmoke=ds41_smoke5 summary=yes log=yes\n", "alerts=none\n")
    assert a["jupiter"]["jobs"] == ["1:RUNNING:1"]
    assert a["jupiter"]["smoke"] == ["smoke=ds41_smoke5 summary=no log=no"]
    assert b["jupiter"]["smoke"] == ["smoke=ds41_smoke5 summary=yes log=yes"]
    assert len(mod._diff(a, b)) >= 1


def test_cluster_watch_rejects_squeue_failure():
    import importlib.util
    watch = ROOT / "scripts/korbi/jupiter/cluster_watch_local.py"
    spec = importlib.util.spec_from_file_location("cwatch4", watch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not mod._jupiter_healthy("time=... pending=0 running=0 squeue_rc=1 sacct_rc=0\n")
    assert mod._jupiter_healthy("time=... pending=0 running=0 squeue_rc=0 sacct_rc=0\n")


def test_cluster_watch_keeps_waiting_on_unhealthy_snapshot():
    # The main loop now waits for a healthy snapshot instead of exiting after 3 stale reads.
    import inspect
    import importlib.util
    watch = ROOT / "scripts/korbi/jupiter/cluster_watch_local.py"
    spec = importlib.util.spec_from_file_location("cwatch5", watch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = inspect.getsource(mod.main)
    assert "failures >= 10" in src and "if not jup_ok:" in src


def test_cluster_watch_sorts_job_order():
    import importlib.util
    watch = ROOT / "scripts/korbi/jupiter/cluster_watch_local.py"
    spec = importlib.util.spec_from_file_location("cwatch6", watch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod._signature("job=2|b|PENDING|4\njob=1|a|RUNNING|1\n", "alerts=none\n")
    b = mod._signature("job=1|a|RUNNING|1\njob=2|b|PENDING|4\n", "alerts=none\n")
    assert a == b and a["jupiter"]["jobs"] == ["1:RUNNING:1", "2:PENDING:4"]


def test_cluster_watch_supports_persistent_mode():
    import inspect
    import importlib.util
    watch = ROOT / "scripts/korbi/jupiter/cluster_watch_local.py"
    spec = importlib.util.spec_from_file_location("cwatch7", watch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = inspect.getsource(mod.main)
    assert "--persistent" in src and "if not args.persistent" in src
