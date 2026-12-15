"""BashBackend.env must reach the command (it was declared but unused until 2026-12-15)."""

from __future__ import annotations

from oellm_autoexp.backends.base import BashBackend, BashBackendConfig


def test_env_is_exported_before_the_command():
    b = BashBackend(BashBackendConfig(command="python x.py --a 1",
                                      env={"SPEC": "dspark5", "EXTRA_ARGS": "--enable-prefix-caching --max-num-seqs 512"}))
    out = b.build_launch_command()
    assert out.startswith('export SPEC="dspark5" EXTRA_ARGS="--enable-prefix-caching --max-num-seqs 512"; ')
    assert out.endswith("python x.py --a 1")
    b.validate()


def test_no_env_leaves_the_command_alone():
    b = BashBackend(BashBackendConfig(command="echo hi", env={}))
    assert b.build_launch_command() == "echo hi"


def test_quotes_in_values_are_escaped_and_validate_passes():
    b = BashBackend(BashBackendConfig(command="run", env={"X": 'a"b', "Y": "c\\d"}))
    out = b.build_launch_command()
    assert 'X="a\\"b"' in out and 'Y="c\\\\d"' in out
    b.validate()
