"""Regression checks for the LUMI synthgen launcher: per-element plan files (no race) and startup/context knobs."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/korbi/lumi/synthgen_lumi.sh"


def test_script_syntax():
    r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_plan_rewrite_is_private_per_array_element():
    text = SCRIPT.read_text()
    assert "TAG=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}.${SLURM_ARRAY_TASK_ID:-0}" in text
    assert "LPLAN=$B/plans/$STEM.$MODE.$TAG.yaml" in text
    assert 'trap \'rm -f "$LPLAN_TMP"\' EXIT' in text
    assert 'mv -f "$LPLAN_TMP" "$LPLAN"' in text


def test_startup_timeout_and_context_limit_are_configurable():
    text = SCRIPT.read_text()
    assert "STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-10800}" in text
    assert "export MAXLEN=${MAXLEN:-98304}" in text
    assert 'MAXLEN=$MAXLEN bash $B/serve_lumi.sh' in text
