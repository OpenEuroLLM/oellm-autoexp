"""Smoke checks for the LUMI fleet monitor/autopilot operator scripts."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTOPILOT = ROOT / "scripts/korbi/lumi/lumi_fleet_autopilot.py"
MONITOR = ROOT / "scripts/korbi/lumi/lumi_queue_monitor.sh"
LAUNCHER = ROOT / "scripts/korbi/lumi/synthgen_lumi.sh"
DATAGEN_MONITOR = ROOT / "scripts/korbi/lumi/lumi_datagen_monitor.py"


def test_autopilot_compiles():
    subprocess.run([sys.executable, "-m", "py_compile", str(AUTOPILOT)], check=True)
    subprocess.run([sys.executable, "-m", "py_compile", str(DATAGEN_MONITOR)], check=True)


def test_shell_scripts_parse():
    for path in (MONITOR, LAUNCHER):
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_autopilot_uses_new_launcher_limits():
    text = AUTOPILOT.read_text()
    assert "MAXLEN=98304,STARTUP_TIMEOUT_S=10800" in text
    assert "--job-name=pk_synth_auto" in text
    assert "squeue" in text and "sbatch" in text
    assert '"tool_pi"' in text


def test_launcher_exports_pi_harness_runtime():
    text = LAUNCHER.read_text()
    for frag in ("OELLM_PI_NODE", "OELLM_PI_ROOT", "OELLM_PI_PLUGINS",
                 "OELLM_TOOL_CONFIG", "tool_traces_v0_lumi.yaml", "SYNTHGEN_SITE=lumi"):
        assert frag in text
