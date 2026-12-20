"""Typed adapters of the ten ``traces/synth`` generators (migration M0).

Each config holds exactly the options of the implementation's ``run()`` (``levels``: plus ``generate()``, which
``run`` forwards ``**kw`` to); ``tests/unit/synthgen/test_synthgen_configs.py`` checks every field against the real
signature, so a renamed kwarg fails the test instead of being swallowed by ``**_``. Options default to ``None`` =
the client's default (``synth_v0.yaml`` ``generators.<name>`` block, else the function default), and only the set
ones go into ``--kwargs``, so a converted plan produces the same client argv as before.

``synth_data.py run`` validates its merged kwargs with :func:`validate_kwargs` (the thin-wrapper half of M0).
"""

from __future__ import annotations

import dataclasses as _dc
import json
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping

from compoconf import parse_config, register

from . import SYNTH_CLI, ArgvContext, BaseGenerator, GeneratorConfig


def user_noise_dict(cfg: Any) -> dict | None:
    """Plain dict of a ``usernoise.UserNoiseConfig`` (or None) for ``--kwargs`` / client argv."""
    if cfg is None or not getattr(cfg, "enabled", False):
        return None
    d = _dc.asdict(cfg) if _dc.is_dataclass(cfg) else dict(cfg)
    d.pop("class_name", None)
    return d


class SynthAdapter(BaseGenerator):
    """``synth_data.py run --gen <impl>``; in-process: ``traces.synth.<module>.run``.

    Typed plans own typo noise (task ``user_noise`` for generation time, ``NoiseStep`` for export time), so the
    client gets ``--no-noise`` (the ``synth_v0.yaml`` legacy noise block stays for direct ``synth_data.py`` calls).
    ``accepts_user_noise``: the run() takes the unified ``user_noise`` block (chat: its user turns are simulated)."""

    impl: ClassVar[str] = ""
    module: ClassVar[str] = ""
    accepts_noise: ClassVar[bool] = False       # run() takes the legacy noise block (chat)
    accepts_user_noise: ClassVar[bool] = False  # run() takes the unified usernoise block (chat)

    @property
    def stem(self) -> str:
        return self.impl

    def validate(self) -> None:
        super().validate()
        from oellm_autoexp.traces.synth import GENERATORS

        if self.impl not in GENERATORS:
            raise ValueError(f"{type(self).__name__}: {self.impl!r} is not in traces.synth.GENERATORS")

    def client_argv(self, ctx: ArgvContext) -> list[str]:
        cfg = self.config
        argv = [SYNTH_CLI, "run", "--config", cfg.client_config or ctx.plan.client_config,
                "--teacher", cfg.teacher, "--aux-teacher", self.aux_name, "--url", f"{ctx.url}/v1",
                "--gen", self.impl, "--n", str(int(ctx.remaining)), "--concurrency", str(int(ctx.concurrency))]
        if ctx.shuffle:
            argv.append("--shuffle")
        argv += ["--seed", str(int(ctx.seed)), "--out", ctx.out]
        from ..config import uses_unified_noise

        if uses_unified_noise(getattr(ctx, "task", None)):
            argv.append("--no-noise")           # typed plans own typo noise: no legacy synth_v0 noise block
        if ctx.items:
            argv += ["--items", ctx.items]
        opts = self.options()
        un = user_noise_dict(getattr(getattr(ctx, "task", None), "user_noise", None))
        if un and self.accepts_user_noise:
            opts["user_noise"] = un
        if opts:
            argv += ["--kwargs", json.dumps(opts, separators=(",", ":"))]
        return argv

    def run_kwargs(self, client_cfg: Mapping[str, Any], noise: Mapping | None = None,
                   user_noise: Any = None) -> dict:
        """The kwargs ``synth_data.py run`` passes: the client config's block, the typed options over it, and
        the noise block only where ``run()`` takes it (legacy noise or the unified usernoise config)."""
        kw = dict((client_cfg.get("generators") or {}).get(self.impl) or {})
        kw.update(self.options())
        if noise and self.accepts_noise:
            kw.setdefault("noise", dict(noise))
        un = user_noise_dict(user_noise)
        if un and self.accepts_user_noise:
            kw.setdefault("user_noise", un)
        return kw

    async def generate(self, items: list[dict], ctx) -> list[dict]:
        import importlib

        from ..teacher import client_config

        mod = importlib.import_module(f"oellm_autoexp.traces.synth.{self.module}")
        cfg = client_config(self.config.client_config) if self.config.client_config else {}
        return await mod.run(ctx.teacher, ctx.aux, items, n=ctx.n, seed=ctx.seed, skip=ctx.skip,
                             concurrency=ctx.concurrency, on_record=ctx.on_record,
                             **self.run_kwargs(cfg, ctx.noise, getattr(ctx, "user_noise", None)))


# --------------------------------------------------------------------------- the ten adapters


@dataclass(kw_only=True)
class LevelsGeneratorConfig(GeneratorConfig):
    """Thinking levels (levels.py): arms = [{name, effort, steer, samples}], level selection ratios."""

    class_name: str = "LevelsGenerator"
    arms: list[dict[str, Any]] | None = None
    low_ratio: float | None = None
    high_ratio: float | None = None
    no_think: bool | None = None


@register
class LevelsGenerator(SynthAdapter):
    config: LevelsGeneratorConfig
    impl = "levels"
    module = "levels"


@dataclass(kw_only=True)
class NothinkGeneratorConfig(GeneratorConfig):
    class_name: str = "NothinkGenerator"
    augment_frac: float | None = None


@register
class NothinkGenerator(SynthAdapter):
    config: NothinkGeneratorConfig
    impl = "nothink"
    module = "nothink"


@dataclass(kw_only=True)
class BridgeGeneratorConfig(GeneratorConfig):
    """Reasoning-language policy (bridge.py doc, synthetic_data.md §12): ``conditions`` = shares of free /
    instr_en / instr_other / nothink_flag; ``other_langs`` / ``other_input``: the instructed other language;
    ``instr_system``: share of instructions in the system turn (else appended to the user message);
    ``free_hidden_note``: share of free rows whose teacher gets the hidden "think in English" note; ``retries``;
    ``lang_judge``: the aux teacher resolves unsure hr / mt / no / sk."""

    class_name: str = "BridgeGenerator"
    langs: list[str] | None = None
    write_prompts: int | None = None
    bridge_note: bool | None = None
    conditions: dict[str, float] | None = None
    other_langs: list[str] | None = None
    other_input: float | None = None
    instr_system: float | None = None
    free_hidden_note: float | None = None
    retries: int | None = None
    lang_judge: bool | None = None


@register
class BridgeGenerator(SynthAdapter):
    config: BridgeGeneratorConfig
    impl = "bridge"
    module = "bridge"


@dataclass(kw_only=True)
class MtifGeneratorConfig(GeneratorConfig):
    class_name: str = "MtifGenerator"
    turns: list[int] | None = None
    think_frac: float | None = None
    retries: int | None = None
    max_prompt_chars: int | None = None


@register
class MtifGenerator(SynthAdapter):
    config: MtifGeneratorConfig
    impl = "mtif"
    module = "mtif"


@dataclass(kw_only=True)
class SafetyGeneratorConfig(GeneratorConfig):
    class_name: str = "SafetyGenerator"
    think_frac: float | None = None
    edgy: int | None = None
    edgy_langs: list[str] | None = None
    max_prompt_chars: int | None = None


@register
class SafetyGenerator(SynthAdapter):
    config: SafetyGeneratorConfig
    impl = "safety"
    module = "safety"


@dataclass(kw_only=True)
class IdentityGeneratorConfig(GeneratorConfig):
    class_name: str = "IdentityGenerator"
    langs: list[str] | None = None
    per_row: int | None = None
    think_frac: float | None = None
    max_len_ratio: float | None = None


@register
class IdentityGenerator(SynthAdapter):
    config: IdentityGeneratorConfig
    impl = "identity"
    module = "identity"


@dataclass(kw_only=True)
class LongctxGeneratorConfig(GeneratorConfig):
    class_name: str = "LongctxGenerator"
    n_questions: int | None = None
    think_frac: float | None = None
    min_answer_words: int | None = None
    max_answer_chars: int | None = None
    need_multi_part: bool | None = None
    max_doc_chars: int | None = None


@register
class LongctxGenerator(SynthAdapter):
    config: LongctxGeneratorConfig
    impl = "longctx"
    module = "longctx"


@dataclass(kw_only=True)
class ChatGeneratorConfig(GeneratorConfig):
    class_name: str = "ChatGenerator"
    min_user_turns: int | None = None
    max_user_turns: int | None = None
    en_frac: float | None = None
    think_frac: float | None = None


@register
class ChatGenerator(SynthAdapter):
    config: ChatGeneratorConfig
    impl = "chat"
    module = "chat"
    accepts_noise = True
    accepts_user_noise = True


@dataclass(kw_only=True)
class RegenGeneratorConfig(GeneratorConfig):
    class_name: str = "RegenGenerator"
    sources: list[str] | None = None
    think_frac: float | None = None


@register
class RegenGenerator(SynthAdapter):
    config: RegenGeneratorConfig
    impl = "regen"
    module = "regen"


@dataclass(kw_only=True)
class ProblemsGeneratorConfig(GeneratorConfig):
    """Problem synthesis (problemgen.py). ``domain`` code / tool execute in the bwrap sandbox: runner
    ``synth_container``."""

    class_name: str = "ProblemsGenerator"
    domain: str | None = None
    k: int | None = None
    min_agree: int | None = None


@register
class ProblemsGenerator(SynthAdapter):
    config: ProblemsGeneratorConfig
    impl = "problems"
    module = "problemgen"

    def validate(self) -> None:
        super().validate()
        dom = self.config.domain or "math"
        if dom not in ("math", "code", "if", "tool"):
            raise ValueError(f"ProblemsGenerator: domain must be math / code / if / tool, got {dom!r}")
        if dom in ("code", "tool") and self.config.runner != "synth_container":
            raise ValueError(f"ProblemsGenerator: domain {dom} runs the sandbox -> runner: synth_container")


ADAPTERS: dict[str, type[SynthAdapter]] = {c.impl: c for c in (
    LevelsGenerator, NothinkGenerator, BridgeGenerator, MtifGenerator, SafetyGenerator, IdentityGenerator,
    LongctxGenerator, ChatGenerator, RegenGenerator, ProblemsGenerator)}


def adapter_for(impl: str, options: Mapping[str, Any] | None = None, **base) -> SynthAdapter:
    """The typed adapter of ``impl`` with ``options`` parsed strictly (unknown option / wrong type -> error)."""
    if impl not in ADAPTERS:
        raise ValueError(f"unknown synth generator {impl!r}; known: {', '.join(sorted(ADAPTERS))}")
    import typing

    cls = ADAPTERS[impl]
    cfg_cls = typing.get_type_hints(cls)["config"]
    data = {"class_name": cls.__name__, **base, **dict(options or {})}
    try:
        cfg = parse_config(cfg_cls, data)
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"generator {impl}: {e}") from None
    return cls(cfg)


def validate_kwargs(impl: str, kwargs: Mapping[str, Any]) -> dict:
    """``synth_data.py run``: the merged ``generators.<impl>`` block + ``--kwargs`` against the typed config.
    Returns the kwargs unchanged; raises on an unknown option or a wrong type. ``noise`` (legacy block) and
    ``user_noise`` (the plan's unified block, injected by the typed adapter for chat) are client plumbing, not config."""
    kw = {k: v for k, v in dict(kwargs).items() if k not in ("noise", "user_noise")}
    adapter_for(impl, kw)
    return dict(kwargs)
