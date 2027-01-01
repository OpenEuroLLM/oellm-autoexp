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
