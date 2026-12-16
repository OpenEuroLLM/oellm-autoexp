"""The block registry and the anneal mix config agree in both directions (synthgen_unification.md §8)."""

import yaml

from synthgen_helpers import ROOT

from oellm_autoexp.synthgen import blocks

MIX = ROOT / "config/posttrain/anneal_groups_v1.yaml"


def test_registry_matches_mix_config():
    errors, warnings = blocks.check_mix_groups(MIX)
    assert errors == [], errors
    # only the proposed blocks (open decision §9.1) may lack a group
    assert all("proposed block" in w for w in warnings)
    assert {w.split(":")[0] for w in warnings} <= {f"block {b}" for b, v in blocks.BLOCKS.items() if v.proposed}
    assert blocks.check_categories() == []


def _mix(tmp_path, groups):
    p = tmp_path / "mix.yaml"
    p.write_text(yaml.safe_dump({"groups": {"CH": {"extra": [{"name": n, "glob": g} for n, g in groups]}}}))
    return p


def test_both_directions(tmp_path):
    good = [(b.group, f"anneal_sources/chat_sft_v1/{b.dir}/*/*_text_document.idx")
            for b in blocks.BLOCKS.values() if not b.proposed]
    assert blocks.check_mix_groups(_mix(tmp_path, good))[0] == []
    # a block whose group is missing
    errors, _ = blocks.check_mix_groups(_mix(tmp_path, good[1:]))
    assert any("B1_general" in e for e in errors)
    # a group that globs another directory
    errors, _ = blocks.check_mix_groups(_mix(tmp_path, [(good[0][0], "anneal_sources/chat_sft_v1/B1_chat/*")] + good[1:]))
    assert any("globs" in e for e in errors)
    # a CH group without a block
    errors, _ = blocks.check_mix_groups(_mix(tmp_path, good + [("CH_B11_new", "anneal_sources/chat_sft_v1/B11/*")]))
    assert any("CH_B11_new" in e for e in errors)
