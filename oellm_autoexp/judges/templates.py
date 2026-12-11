"""Versioned judge prompt templates (``config/judges/<name>.yaml``)."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any, Mapping

TEMPLATE_DIR = Path(os.environ.get("OELLM_JUDGE_TEMPLATES",
                                   Path(__file__).resolve().parents[2] / "config" / "judges"))


@dataclasses.dataclass(frozen=True)
class JudgeTemplate:
    name: str
    version: str
    kind: str
    system: str
    user: str
    sampling: Mapping[str, Any]
    labels: Mapping[str, float] | None = None

    def messages(self, **fields: Any) -> list[dict[str, str]]:
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs.append({"role": "user", "content": _format(self.user, fields)})
        return msgs


class _Missing(dict):
    def __missing__(self, key: str) -> str:
        raise KeyError(f"judge template field {key!r} not given")


def _format(text: str, fields: Mapping[str, Any]) -> str:
    # str.format_map, but braces inside the *values* (code, JSON) are never interpreted
    return text.format_map(_Missing({k: ("" if v is None else str(v)) for k, v in fields.items()}))


def load_template(name_or_path: str | os.PathLike) -> JudgeTemplate:
    import yaml

    p = Path(name_or_path)
    if not p.suffix:
        p = TEMPLATE_DIR / f"{name_or_path}.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    for key in ("name", "version", "kind", "user"):
        if key not in d:
            raise ValueError(f"{p}: judge template needs {key!r}")
    return JudgeTemplate(name=d["name"], version=str(d["version"]), kind=d["kind"],
                         system=d.get("system", ""), user=d["user"],
                         sampling=dict(d.get("sampling") or {}), labels=d.get("labels"))
