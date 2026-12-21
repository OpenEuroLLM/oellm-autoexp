"""The single block / category registry (synthgen_unification.md §3.6, migration M4).

One vocabulary instead of three: a plan task names a **category**; the category names its anneal chat **block**;
the block names its export directory (``chat_sft_v1/<dir>/<dataset>``) and the ``CH_<...>`` group of
``config/posttrain/anneal_groups_v1.yaml`` that globs it. :func:`check_mix_groups` compares :data:`BLOCKS` with the
mix config in both directions, so a renamed block cannot silently export into a directory no group reads, and a
new CH group cannot exist without a block.

Blocks marked ``proposed`` (B9_behaviour, B10_world) have no mix group yet (open decision §9.1): a missing glob is
a warning for them, an error for every other block.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

MIX_GROUPS = "config/posttrain/anneal_groups_v1.yaml"
# CH groups of the mix that are not synthgen blocks (masked views of the v8 SFT sets, mask_chatml_shards.py)
NON_BLOCK_GROUPS = frozenset({"CH_v8_sft_masked"})


@dataclasses.dataclass(frozen=True)
class Block:
    """One chat block of the anneal (README §5.2)."""

    dir: str                      # anneal_sources/chat_sft_v1/<dir>/<dataset>
    group: str                    # CH_<...> group of anneal_groups_v1.yaml
    evals: tuple[str, ...] = ()   # the eval rows that gate it
    proposed: bool = False        # no mix group yet (a decision is pending)
    description: str = ""         # one-line meaning (dashboard glossary / docs)


BLOCKS: dict[str, Block] = {
    "B1_general": Block("B1_general", "CH_B1_general_chat", ("IFEval", "MT-Bench-style judge"),
                        description="General chat, no-think chat, identity and intent clarification"),
    "B2_reasoning": Block("B2_reasoning", "CH_B2_reasoning_traces", ("AIME24", "MATH500", "GPQA"),
                          description="Reasoning levels, math/code problem seeds and think regeneration"),
    "B3_if": Block("B3_if", "CH_B3_instruction_following", ("IFEval", "IFBench", "Multi-IF T3"),
                   description="Instruction following: single-turn and multi-turn, human/spec/doc-grounded"),
    "B4_rc": Block("B4_rc", "CH_B4_rc_abstention", ("SQuAD v2", "CoQA", "SimpleQA-style pair"),
                   description="Reading comprehension with calibrated unanswerable questions"),
    "B5_tools": Block("B5_tools", "CH_B5_tool_use", ("BFCL", "tau2-bench"),
                      description="Agentic tool sessions, function calling, intent sessions and exploration"),
    "B6_multilingual": Block("B6_multilingual", "CH_B6_multilingual", ("MGSM", "Belebele", "Global-MMLU"),
                             description="Multilingual / bridge prompts in 24 EU languages"),
    "B7_long": Block("B7_long", "CH_B7_long_context", ("RULER 32k/64k", "LongBench v2"),
                     description="Long-context QA, long documents and related-document bundles"),
    "B8_safety": Block("B8_safety", "CH_B8_safety", ("XSTest", "HarmBench subset"),
                       description="Edgy-but-benign compliance, harmful refusal and safety regeneration"),
    # new categories (synthgen_unification.md §5); separate blocks keep the micro-anneal arms interpretable (§9.1)
    "B9_behaviour": Block("B9_behaviour", "CH_B9_behaviour", ("sycophancy bench", "XSTest"), proposed=True,
                          description="Sycophancy pushback and premise challenge (proposed block)"),
    "B10_world": Block("B10_world", "CH_B10_world", ("held-out fs / net / doc-state splits",), proposed=True,
                       description="Held-out filesystem / network / document-state worlds (proposed block)"),
}


@dataclasses.dataclass(frozen=True)
class Category:
    """A capability target: the block it feeds, its proposed share of the chat group CH and its gate evals.

    ``share_of_ch`` comes from ``synth_v0.yaml`` ``shares_proposed`` (synthetic_data.md §4) where one exists; the
    coverage report compares it with the generated tokens (advisory, §9.6).
    """

    block: str
    share_of_ch: float = 0.0
    target_tokens: int = 0
    evals: tuple[str, ...] = ()
    generators: tuple[str, ...] = ()        # implementing generator classes (documentation, coverage report)
    proposed: bool = False


CATEGORIES: dict[str, Category] = {
    "general": Category("B1_general", 0.05, 75_000_000, ("MT-Bench-style judge",), ("ChatGenerator",)),
    "nothink": Category("B1_general", 0.06, 30_000_000, ("IFEval",), ("NothinkGenerator",)),
    "levels": Category("B2_reasoning", 0.04, 30_000_000, ("AIME24", "MATH500"), ("LevelsGenerator",)),
    "math": Category("B2_reasoning", 0.0, 10_000_000, ("AIME24", "MATH500", "MGSM"), ("ProblemsGenerator",)),
    "code": Category("B2_reasoning", 0.0, 5_000_000, ("LiveCodeBench",), ("ProblemsGenerator",)),
    "if": Category("B3_if", 0.0, 5_000_000, ("IFEval", "IFBench"), ("ProblemsGenerator",)),
    "if_multi_turn": Category("B3_if", 0.015, 20_000_000, ("Multi-IF T1-T3",), ("MtifGenerator",)),
    "tool": Category("B5_tools", 0.0, 155_000_000, ("BFCL", "tau2-bench"),
                     ("ToolFcGenerator", "ToolEnvGenerator", "ToolPiGenerator", "ProblemsGenerator")),
    "multilingual": Category("B6_multilingual", 0.05, 55_000_000, ("MGSM", "Belebele"), ("BridgeGenerator",)),
    "long": Category("B7_long", 0.04, 100_000_000, ("RULER 32k/64k", "LongBench v2"),
                     ("LongctxGenerator", "LongDocGenerator")),
    "safety": Category("B8_safety", 0.02, 25_000_000, ("XSTest", "HarmBench subset"), ("SafetyGenerator",)),
    # identity rows are rendered once the model name is decided (no block until then)
    "identity": Category("B1_general", 0.002, 1_000_000, (), ("IdentityGenerator",)),
    "regen": Category("B1_general", 0.0, 0, (), ("RegenGenerator",)),
    # §5 new categories
    "sycophancy": Category("B9_behaviour", 0.01, 5_000_000, ("sycophancy bench",),
                           ("PushbackGenerator", "PremiseGenerator"), proposed=True),
    # questioning the user's intent: clarify / surface goals / state risks, and NOT asking on clear requests
    # (mt_noise_intent.md §3); B1 so it is sampled (B9_behaviour has no mix group yet; move once it has one)
    "intent": Category("B1_general", 0.0, 0, ("intent judge (ask / warn when warranted)", "XSTest"),
                       ("IntentGenerator", "IntentSessionGenerator")),
    "calibration": Category("B4_rc", 0.0, 0, ("SimpleQA-style pair", "SQuAD v2"), (), proposed=True),
    # grounded reading comprehension with calibrated unanswerable questions (rc_longctx_tools_wave2.md)
    "rc": Category("B4_rc", 0.0, 0, ("SQuAD v2", "CoQA", "Belebele"), ("RcGenerator",)),
    "world": Category("B10_world", 0.0, 0, ("held-out fs / net / doc-state splits",), (), proposed=True),
    "retrieval": Category("B5_tools", 0.0, 0, ("held-out multi-hop",), (), proposed=True),
}


def block_of(name: str) -> Block:
    try:
        return BLOCKS[name]
    except KeyError:
        raise KeyError(f"unknown block {name!r}; known: {', '.join(sorted(BLOCKS))}") from None


def group_globs(mix_groups: str | Path = MIX_GROUPS) -> dict[str, str]:
    """``{CH group name: glob}`` of the anneal mix config (empty when the file is absent)."""
    import yaml

    p = Path(mix_groups)
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text()) or {}
    out: dict[str, str] = {}

    def walk(node):
        if isinstance(node, dict):
            if "name" in node and "glob" in node and str(node["name"]).startswith("CH_"):
                out[str(node["name"])] = str(node["glob"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return out


def check_mix_groups(mix_groups: str | Path = MIX_GROUPS, used: set[str] | None = None
                     ) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` of the block <-> mix-config mapping, both directions.

    * every block's group must exist and glob ``chat_sft_v1/<dir>/`` (a ``proposed`` block: warning only);
    * every ``CH_`` group of the mix must be a block's group (or in :data:`NON_BLOCK_GROUPS`).

    ``used``: only these blocks are checked in the first direction (a plan's blocks); None = all.
    """
    globs = group_globs(mix_groups)
    if not globs:
        return [f"mix config {mix_groups} not found or has no CH_ groups"], []
    errors, warnings = [], []
    for name, b in BLOCKS.items():
        if used is not None and name not in used:
            continue
        glob = globs.get(b.group)
        if glob is None:
            msg = f"block {name}: group {b.group} has no entry in {mix_groups}"
            (warnings if b.proposed else errors).append(msg + (" (proposed block, §9.1)" if b.proposed else ""))
        elif f"chat_sft_v1/{b.dir}/" not in glob:
            errors.append(f"block {name}: group {b.group} globs {glob!r}, not chat_sft_v1/{b.dir}/")
    groups = {b.group for b in BLOCKS.values()}
    for group, glob in globs.items():
        if group not in groups and group not in NON_BLOCK_GROUPS:
            errors.append(f"mix group {group} ({glob}) has no block in synthgen.blocks.BLOCKS")
    return errors, warnings


def check_categories() -> list[str]:
    """Registry self-consistency: every category's block exists; shares sum to <= 1."""
    problems = [f"category {c}: unknown block {cat.block!r}" for c, cat in CATEGORIES.items()
                if cat.block not in BLOCKS]
    share = sum(c.share_of_ch for c in CATEGORIES.values())
    if share > 1.0 + 1e-9:
        problems.append(f"CATEGORIES share_of_ch sums to {share:.3f} > 1")
    return problems
