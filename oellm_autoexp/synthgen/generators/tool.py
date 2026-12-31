"""The tool-trace generators as GeneratorInterface classes (migration M1).

``tool_traces.py run --gen {fc,env,pi}`` stays the implementation (sandbox, simulators, pi harness untouched); the
classes type its options and build the same client command the pre-unification plan's ``runner: tool`` built. Every
config field is a ``tool_traces.py run`` option (``test_synthgen_configs.py`` checks them against ``--help``).
The client runs in the training image (``runner: tool``: bwrap sandbox, node for pi).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import ClassVar

from compoconf import register

from . import TOOL_CLI, ArgvContext, BaseGenerator, GeneratorConfig


@dataclass(kw_only=True)
class ToolGeneratorConfig(GeneratorConfig):
    """Options of ``tool_traces.py run`` (None / empty = its default). ``judge_url`` None = the task's own
    teacher server; ``workspace_root`` empty = ``/tmp/synthgen_ws_<task>``."""

    runner: str = "tool"
    config: str = "config/posttrain/traces/tool_traces_v0.yaml"
    teachers: str = "config/posttrain/traces/teachers.yaml"
    judge_url: str | None = None
    judge_model: str = "teacher"
    workspace_root: str = ""
    user_teacher: str | None = None
    tool_teacher: str | None = None
    max_retries: int | None = None
    retry_errors: bool = False
    web_store: str | None = None
    keep_sessions: str | None = None
    pi_node: str | None = None
    pi_root: str | None = None


class ToolGenerator(BaseGenerator):
    gen: ClassVar[str] = ""

    @property
    def stem(self) -> str:
        return self.gen

    def validate(self) -> None:
        super().validate()
        if self.config.runner != "tool":
            raise ValueError(f"{type(self).__name__}: tool_traces.py runs in the training image -> runner: tool")

    def validate_teachers(self, client_config: str) -> None:
        from ..teacher import teacher_names

        names = teacher_names(self.config.teachers)
        for role, name in (("teacher", self.config.teacher), ("user_teacher", self.config.user_teacher),
                           ("tool_teacher", self.config.tool_teacher)):
            if name and names and name not in names:
                raise ValueError(f"{role} {name!r} is not in {self.config.teachers}")
        jname = self.judge_name(self.config.teacher)
        if jname:  # the goal judge as a typed cross-family entry (tool_traces.py --judge-endpoint)
            from oellm_autoexp.judges.endpoints import check_cross_family

            check_cross_family(self.config.teacher, jname)

    def client_argv(self, ctx: ArgvContext) -> list[str]:
        c = self.config
        url = f"{ctx.url}/v1"
        config = os.environ.get("OELLM_TOOL_CONFIG") or c.config
        argv = [TOOL_CLI, "run", "--gen", self.gen, "--items", ctx.items or "", "--out", ctx.out,
                "--config", config, "--teachers", c.teachers, "--teacher", c.teacher,
                "--url", f"{c.teacher}={url}",
                *(["--judge-endpoint", self.judge_name(c.teacher)] + (["--judge-url", c.judge_url] if c.judge_url else [])
                  if self.judge_name(c.teacher) else
                  ["--judge-url", c.judge_url or url, "--judge-model", c.judge_model]),
                "--concurrency", str(int(ctx.concurrency)), "--limit", str(int(ctx.remaining)),
                "--seed", str(int(ctx.seed)), "--workspace-root", c.workspace_root or f"/tmp/synthgen_ws_{ctx.task.name}"]
        for flag, val in (("--user-teacher", c.user_teacher), ("--tool-teacher", c.tool_teacher),
                          ("--max-retries", c.max_retries), ("--web-store", c.web_store),
                          ("--keep-sessions", c.keep_sessions), ("--pi-node", c.pi_node), ("--pi-root", c.pi_root)):
            if val is not None:
                argv += [flag, str(val)]
        if c.retry_errors:
            argv.append("--retry-errors")
        return argv

    async def generate(self, items, ctx):
        raise NotImplementedError(f"{type(self).__name__} runs as its client (tool_traces.py run) in the "
                                  "training image; use synthgen_run.py / synthgen.py plan")


@dataclass(kw_only=True)
class ToolFcGeneratorConfig(ToolGeneratorConfig):
    """Function calling over mock domains (``fc_items``)."""

    class_name: str = "ToolFcGenerator"


@register
class ToolFcGenerator(ToolGenerator):
    config: ToolFcGeneratorConfig
    gen = "fc"


@dataclass(kw_only=True)
class ToolEnvGeneratorConfig(ToolGeneratorConfig):
    """fs + exec environments with follow-ups (``sessions_env``)."""

    class_name: str = "ToolEnvGenerator"


@register
class ToolEnvGenerator(ToolGenerator):
    config: ToolEnvGeneratorConfig
    gen = "env"


@dataclass(kw_only=True)
class ToolPiGeneratorConfig(ToolGeneratorConfig):
    """The pi coding-agent harness (``sessions_pi``)."""

    class_name: str = "ToolPiGenerator"


@register
class ToolPiGenerator(ToolGenerator):
    config: ToolPiGeneratorConfig
    gen = "pi"


TOOL_GENERATORS = {c.gen: c for c in (ToolFcGenerator, ToolEnvGenerator, ToolPiGenerator)}
