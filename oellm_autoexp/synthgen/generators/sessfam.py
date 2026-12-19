"""The teacher-designed session families as native generators (synthgen/sessfam, session_families.md).

Client: ``synthgen.py run-task`` (in-process ``generate``). ``runner: tool`` = the training image (sandbox: bwrap /
rlimit, pandas, node), and the export goes through ``tool_traces.py export`` (records are tool traces:
``conversation`` + ``tools`` + ``verify``). Items: ``FacetSource`` (sessfam/facets.py).

Per item: design (teacher, role ``designer``) -> validation in the sandbox -> solve (teacher as the assistant,
real tools, every user turn verified). Design tokens are part of the record's usage, so generated / kept counts
them. A dropped design is a record too (``drop_reasons``: ``design_invalid:*``, ``solution_failed:*``,
``trivial_*``, ``hidden_heldout``, ...).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, ClassVar

from compoconf import register

from ..sessfam import facets  # noqa: F401  (registers FacetSource)
from ..sessfam.ifturns import IfTurnsConfig
from . import BaseGenerator, GeneratorConfig


@dataclass(kw_only=True)
class SessionFamilyConfig(GeneratorConfig):
    """Common options. ``design_think``: the designer thinks (off by default: with thinking DS-V4.1-Flash spent >= 24k tokens per
    design and hit the limit in the probe; the sandbox validation + repair turn catch broken code instead); ``sandbox``: SandboxConfig
    overrides for validation and the episode (``workspace_root`` node-local on MN5); ``env``: env_followups.EnvConfig
    overrides of the solve loop; ``repair_rounds``: design repair turns (the validation failure goes back to
    the designer); ``heldout``: capeval held-out signatures (cool2t_items ``_heldout/sigs.json`` or
    the capeval directory), None = no exclusion."""

    runner: str = "tool"
    design_think: bool = False
    design_max_tokens: int = 16000
    repair_rounds: int = 2
    sandbox: dict[str, Any] = field(default_factory=dict)
    env: dict[str, Any] = field(default_factory=dict)
    heldout: str | None = None
    # multi-turn user instructions checked on every later reply / tool call (sessfam/ifturns.py, mt_noise_intent.md
    # §1); share 0 = off (the session as before). Families: data / repo / web / explore (solve_session).
    if_turns: IfTurnsConfig = field(default_factory=IfTurnsConfig)


class SessionFamilyGenerator(BaseGenerator):
    family: ClassVar[str] = ""

    @property
    def stem(self) -> str:
        return self.module().GEN

    def module(self):
        raise NotImplementedError

    def validate(self) -> None:
        super().validate()
        if self.config.runner not in ("tool", "synth_container"):
            raise ValueError(f"{type(self).__name__}: the sandbox needs the training image (runner: tool)")
        if float(self.config.if_turns.share) > 0:
            self.config.if_turns.check()

    async def generate(self, items: list[dict], ctx) -> list[dict]:
        from oellm_autoexp.traces.synth.common import gather_limited

        mod = self.module()
        todo = [it for it in items if str(it["id"]) not in ctx.skip]
        if ctx.n is not None:
            todo = todo[: int(ctx.n)]

        async def one(it):
            try:
                rec = await mod.run_item(it, ctx, self.config)
            except Exception as exc:  # noqa: BLE001 - recorded (an error record is retried on resume? no: kept)
                rec = {"id": f"{it['id']}:{mod.GEN}", "item_id": str(it["id"]), "generator": mod.GEN, "keep": False,
                       "error": f"{type(exc).__name__}: {str(exc)[:400]}", "drop_reasons": ["exception"],
                       "meta": {"family": mod.GEN, "facets": it.get("facets")}}
            recs = rec if isinstance(rec, list) else [rec]
            for r in recs:
                r.setdefault("item_id", str(it["id"]))
                r["task"] = ctx.task
                if ctx.on_record:
                    ctx.on_record(r)
            return recs

        return [r for rs in await gather_limited([one(it) for it in todo], int(ctx.concurrency)) for r in rs]


# ------------------------------------------------------------------------------------------------ family 1


@dataclass(kw_only=True)
class DataTaskGeneratorConfig(SessionFamilyConfig):
    class_name: str = "DataTaskGenerator"


@register
class DataTaskGenerator(SessionFamilyGenerator):
    config: DataTaskGeneratorConfig

    def module(self):
        from ..sessfam import datatask

        return datatask


@dataclass(kw_only=True)
class RealDataGeneratorConfig(SessionFamilyConfig):
    """Data-analysis sessions over REAL tables (sessfam/realdata.py; items: the rclong ``data_tables`` pool)."""

    class_name: str = "RealDataGenerator"


@register
class RealDataGenerator(SessionFamilyGenerator):
    config: RealDataGeneratorConfig

    def module(self):
        from ..sessfam import realdata

        return realdata


# ------------------------------------------------------------------------------------------------ family 2


@dataclass(kw_only=True)
class SynthRepoGeneratorConfig(SessionFamilyConfig):
    """``max_mutants``: AST mutants tried per repo (mutation bugs); ``min_hidden_tests``: the hidden suite size a
    design needs."""

    class_name: str = "SynthRepoGenerator"
    max_mutants: int = 16
    min_hidden_tests: int = 8


@register
class SynthRepoGenerator(SessionFamilyGenerator):
    config: SynthRepoGeneratorConfig

    def module(self):
        from ..sessfam import synthrepo

        return synthrepo


# ------------------------------------------------------------------------------------------------ family 3


@dataclass(kw_only=True)
class WebTaskGeneratorConfig(SessionFamilyConfig):
    """``web_store``: the offline web store (sqlite, rl/web) used for design AND solving; ``cluster_pages``:
    pages shown to the designer; ``page_chars``: characters per page shown."""

    class_name: str = "WebTaskGenerator"
    web_store: str = ""
    cluster_pages: int = 6
    page_chars: int = 2500
    min_page_chars: int = 600


@register
class WebTaskGenerator(SessionFamilyGenerator):
    config: WebTaskGeneratorConfig

    def module(self):
        from ..sessfam import webtask

        return webtask

    def validate(self) -> None:
        super().validate()
        if not self.config.web_store:
            raise ValueError("WebTaskGenerator needs web_store")


# ------------------------------------------------------------------------------------------------ family 4 / 5


@dataclass(kw_only=True)
class ApiDomainGeneratorConfig(SessionFamilyConfig):
    """``fc``: tool_conversations.FCConfig overrides of the user-simulator loop. ``sessions_per_design``: conversations
    per validated design (other user personas; amortizes the design cost). ``fault_rate`` > 0 injects transient tool
    faults (family 5 uses RecoveryGenerator instead)."""

    class_name: str = "ApiDomainGenerator"
    fc: dict[str, Any] = field(default_factory=dict)
    sessions_per_design: int = 1
    fault_rate: float = 0.0
    call_timeout_s: float = 20.0


@register
class ApiDomainGenerator(SessionFamilyGenerator):
    config: ApiDomainGeneratorConfig

    def module(self):
        from ..sessfam import apidomain

        return apidomain


@dataclass(kw_only=True)
class RecoveryGeneratorConfig(ApiDomainGeneratorConfig):
    """Error recovery (injected faults: per-call probability ``fault_rate``, at least one fault per session) and
    plan-then-execute variants (``plan_kinds`` of the facets) over designed or hand-written mock domains."""

    class_name: str = "RecoveryGenerator"
    fault_rate: float = 0.3


@register
class RecoveryGenerator(SessionFamilyGenerator):
    config: RecoveryGeneratorConfig

    def module(self):
        from ..sessfam import recovery

        return recovery


@dataclass(kw_only=True)
class IntentSessionGeneratorConfig(ApiDomainGeneratorConfig):
    """Questioning the user's intent in API sessions (sessfam/intentsession.py, mt_noise_intent.md §3.2): ``kinds`` =
    confirm_destructive / constraint_conflict / clear_action -> weight (empty = the module's default mix)."""

    class_name: str = "IntentSessionGenerator"
    kinds: dict[str, float] = field(default_factory=dict)


@register
class IntentSessionGenerator(SessionFamilyGenerator):
    config: IntentSessionGeneratorConfig

    def module(self):
        from ..sessfam import intentsession

        return intentsession

    def validate(self) -> None:
        super().validate()
        from ..sessfam.intentsession import KINDS

        bad = sorted(set(self.config.kinds) - set(KINDS))
        if bad:
            raise ValueError(f"IntentSessionGenerator.kinds: unknown {bad}; known {sorted(KINDS)}")


# ------------------------------------------------------------------------------------------------ family 6 / 7


@dataclass(kw_only=True)
class ExploreGeneratorConfig(SessionFamilyConfig):
    """Context gathering in a large workspace (sessfam/explore.py, session_families.md §3.6). ``needle_max_files`` /
    ``needle_max_share``: a question needs a fact in at most max(files, share x workspace files) files; ``max_calls_per_question``: more tool calls in
    one turn drop the session (``search_budget``); ``samples``: solves per validated design, the kept one with the
    fewest tool calls is selected (all count in the cost). Docs only: ``doc_corpus`` (jsonl glob, ``{"id",
    "text"}``: FinePDFs-Edu documents) for the library folders, ``corpus_max_docs`` (index size), ``doc_max_chars``,
    ``exclude_doc_ids`` (jsonl / txt glob of corpus ids that must not appear, e.g. held-out eval documents),
    ``require_library_question`` (drop a design with no question from the library documents: ``no_task:library``)."""

    class_name: str = "ExploreCodeGenerator"
    needle_max_files: int = 2
    needle_max_share: float = 0.03
    max_calls_per_question: int = 40
    samples: int = 1
    doc_corpus: str | None = None
    corpus_max_docs: int = 200000
    doc_max_chars: int = 12000
    exclude_doc_ids: str | None = None
    require_library_question: bool = False


@register
class ExploreCodeGenerator(SessionFamilyGenerator):
    config: ExploreGeneratorConfig

    def module(self):
        from ..sessfam import explore

        return explore


@dataclass(kw_only=True)
class ExploreDocsGeneratorConfig(ExploreGeneratorConfig):
    class_name: str = "ExploreDocsGenerator"


@register
class ExploreDocsGenerator(SessionFamilyGenerator):
    config: ExploreDocsGeneratorConfig

    @property
    def stem(self) -> str:
        return self.module().GEN_DOCS

    def module(self):
        from ..sessfam import explore

        return explore


SESSION_GENERATORS = {c.__name__: c for c in (DataTaskGenerator, SynthRepoGenerator, WebTaskGenerator,
                                               ApiDomainGenerator, RecoveryGenerator, ExploreCodeGenerator,
                                               ExploreDocsGenerator, RealDataGenerator, IntentSessionGenerator)}
_ = dataclasses
