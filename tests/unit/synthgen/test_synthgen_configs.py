"""Typed generator configs match the real implementations (synthgen_unification.md §8): a renamed kwarg fails
here instead of being swallowed by ``**_``."""

import dataclasses
import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from synthgen_helpers import ROOT

from oellm_autoexp.synthgen.generators import BASE_FIELDS
from oellm_autoexp.synthgen.generators.synth import ADAPTERS, adapter_for, validate_kwargs
from oellm_autoexp.synthgen.generators.tool import TOOL_GENERATORS

CLIENT = {"teacher", "aux", "items", "n", "seed", "skip", "concurrency", "on_record", "noise",
          "noise_fn"}   # noise_fn: synthgen's generation-time typo noise hook (mtif follow-ups), not a config option


def _params(fn):
    return {n for n, p in inspect.signature(fn).parameters.items()
            if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}


def _fields(cls):
    import typing

    cfg = typing.get_type_hints(cls)["config"]
    return {f.name for f in dataclasses.fields(cfg)} - BASE_FIELDS


@pytest.mark.parametrize("impl", sorted(ADAPTERS))
def test_adapter_fields_match_signature(impl):
    cls = ADAPTERS[impl]
    mod = importlib.import_module(f"oellm_autoexp.traces.synth.{cls.module}")
    params = _params(mod.run) - CLIENT
    if impl == "levels":          # run() forwards **kw to generate()
        params |= _params(mod.generate) - {"teacher", "items", "arms", "concurrency", "source"}
    fields = _fields(cls)
    assert fields - params == set(), f"{impl}: config fields not in the implementation: {fields - params}"
    assert params - fields == set(), f"{impl}: implementation options without a config field: {params - fields}"


def test_synth_v0_blocks_validate():
    cfg = yaml.safe_load((ROOT / "config/posttrain/traces/synth_v0.yaml").read_text())
    for gen, kw in cfg["generators"].items():
        validate_kwargs(gen, kw)


def test_unknown_or_mistyped_option_fails():
    with pytest.raises(ValueError, match="augment_fraction"):
        validate_kwargs("nothink", {"augment_fraction": 0.3})
    with pytest.raises(ValueError):
        validate_kwargs("mtif", {"retries": "many"})
    with pytest.raises(ValueError, match="unknown synth generator"):
        adapter_for("nope")


def test_noise_only_where_run_takes_it():
    """levels.run forwards **kw to generate(), which has no `noise`: synth_data.py used to crash on it."""
    cfg = yaml.safe_load((ROOT / "config/posttrain/traces/synth_v0.yaml").read_text())
    noise = {"rate": 0.02}
    assert "noise" not in adapter_for("levels").run_kwargs(cfg, noise)
    assert adapter_for("chat").run_kwargs(cfg, noise)["noise"] == noise


def test_tool_fields_are_cli_options():
    help_text = subprocess.run([sys.executable, str(ROOT / "scripts/posttrain/traces/tool_traces.py"), "run", "--help"],
                               cwd=ROOT, capture_output=True, text=True, timeout=120).stdout
    for gen, cls in TOOL_GENERATORS.items():
        for f in _fields(cls) | {"teacher"}:
            assert f"--{f.replace('_', '-')}" in help_text, f"{cls.__name__}.{f} is not a tool_traces.py option"


def test_synth_data_run_rejects_a_typo(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/posttrain/traces/synth_data.py"), "run", "--gen",
                        "nothink", "--n", "1", "--out", str(tmp_path / "o.jsonl"), "--kwargs",
                        '{"augment_fraction": 0.3}'], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "augment_fraction" in r.stderr
    assert not Path(tmp_path / "o.jsonl").exists()
