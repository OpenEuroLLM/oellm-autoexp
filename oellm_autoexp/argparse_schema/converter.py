"""Utilities for bi-directional conversion between argparse and
dictionaries/YAML."""

from __future__ import annotations

import argparse
import re
import shlex
import logging
from argparse import _StoreFalseAction, _StoreTrueAction
from dataclasses import MISSING, dataclass, field
from enum import Enum
from typing import Any
from collections.abc import Iterable, Mapping

LOGGER = logging.getLogger(__name__)


@dataclass(kw_only=True)
class ArgMetadata:
    """Metadata describing an individual argument."""

    arg_type: type | None = None
    default: Any = field(default_factory=MISSING)
    help: str | None = None
    choices: tuple[Any, ...] | None = None
    nargs: str | int | None = None
    element_type: type | None = None


@dataclass(frozen=True)
class ActionSpec:
    """Low-level specification of an argparse Action."""

    option_strings: tuple[str, ...]
    action_type: str
    nargs: int | str | None
    const: Any
    default: Any


def get_arg_metadata(parser: argparse.ArgumentParser) -> dict[str, ArgMetadata]:
    """Extract metadata from an ArgumentParser."""
    metadata: dict[str, ArgMetadata] = {}
    for action in parser._actions:  # noqa: SLF001
        if not action.dest or action.dest == "help":
            continue
        choices = None
        if action.choices is not None:
            normalized: list[Any] = []
            for option in action.choices:
                if isinstance(option, Enum):
                    normalized.append(getattr(option, "value", option.name))
                else:
                    normalized.append(option)
            choices = tuple(normalized)
        element_type: type | None = None
        if action.nargs in {"+", "*"}:
            element_type = action.type or str
        metadata[action.dest] = ArgMetadata(
            arg_type=_extract_action_type(action),
            default=action.default,
            help=action.help or None,
            choices=choices,
            nargs=action.nargs,
            element_type=element_type,
        )
    return metadata


def get_action_specs(parser: argparse.ArgumentParser) -> dict[str, ActionSpec]:
    """Extract action specifications from an ArgumentParser."""
    specs: dict[str, ActionSpec] = {}
    for action in parser._actions:  # noqa: SLF001
        dest = getattr(action, "dest", None)
        if not dest or dest == "help":
            continue
        specs[dest] = ActionSpec(
            option_strings=tuple(action.option_strings),
            action_type=_action_type_name(action),
            nargs=action.nargs,
            const=getattr(action, "const", None),
            default=action.default,
        )
    return specs


def extract_default_args(
    parser: argparse.ArgumentParser,
    exclude: Iterable[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a mapping of parser defaults with optional overrides."""
    namespace = parser.parse_args(args=[])
    exclude_set = {item for item in (exclude or []) if item}
    overrides = dict(overrides or {})

    defaults: dict[str, Any] = {}
    for action in parser._actions:  # noqa: SLF001
        dest = getattr(action, "dest", None)
        if not dest or dest == "help" or dest in exclude_set:
            continue
        if dest in overrides:
            value = overrides[dest]
        else:
            value = getattr(namespace, dest, None)
        if isinstance(value, Enum):
            value = str(value).split(".")[-1]
        defaults[dest] = value
    return defaults


# Characters that need no quoting in a POSIX shell word (shlex's safe set).
_SHELL_UNSAFE = re.compile(r"[^\w@%+=:,./-]", re.ASCII)
# A token starting with "-" that is not a (negative) number.
_LOOKS_LIKE_OPTION = re.compile(r"^-(?![0-9.]+(?:[eE][-+]?[0-9]+)?$)")


def shell_token(token: str) -> str:
    """Quote one argv token for a POSIX shell command line.

    Tokens of plain characters are returned unchanged, so ordinary commands
    render byte-identically. Everything else is double-quoted, which protects
    spaces, ``|``, ``*`` and the like. A token containing ``$`` keeps the variable
    or command substitution the config asks for (``$SLURM_JOB_ID``,
    ``$(hostname)``); in any other token backquotes are escaped too.
    Double rather than single quotes: launch templates wrap the whole command in
    ``bash -c '...'`` (MareNostrum's srun line), where a single-quoted token would
    close the outer quote and leave ``|`` to the outer shell as a pipe.
    """
    if token and not _SHELL_UNSAFE.search(token):
        return token
    out = token.replace("\\", "\\\\").replace('"', '\\"')
    if "$" not in token:
        out = out.replace("`", "\\`")
    return '"' + out + '"'


def build_cmdline_args(
    args: dict[str, Any],
    metadata: Mapping[str, ArgMetadata] | None = None,
    action_specs: Mapping[str, ActionSpec] | None = None,
    *,
    skip_defaults: bool = True,
    list_sep: str | None = None,
    shell_quote: bool = False,
) -> list[str]:
    """Convert a dictionary of arguments back into a list of CLI strings.

    Args:
        args: Argument values
        metadata: Argument metadata
        action_specs: Action specifications
        skip_defaults: Whether to omit arguments that match their default values
        list_sep: If set, join list arguments with this separator into a single token.
                  If None (default), each list element becomes a separate token (space-separated).
        shell_quote: Quote each token for a shell (see ``shell_token``). Set it when the
                  tokens are joined into a command line; leave it off when they go to
                  ``argparse`` or ``subprocess`` as a list.
    """
    cli_args: list[str] = []

    if metadata is None:
        for arg, argval in args.items():
            arg = "--" + arg.replace("_", "-")
            if isinstance(argval, bool) or argval is None:
                if argval:
                    cli_args.append(arg)
            elif list_sep:
                cli_args.append(arg + list_sep + str(argval))
            else:
                cli_args.append(arg)
                cli_args.append(str(argval))
    else:
        coerced = _coerce_arguments(args, metadata)
        for key, value in coerced.items():
            spec = action_specs.get(key)
            if not spec:
                continue
            cli_args.extend(_spec_to_cmdline(spec, value, skip_defaults, list_sep=list_sep))
    if shell_quote:
        cli_args = [shell_token(token) for token in cli_args]
    return cli_args


def _coerce_arguments(args: dict[str, Any], metadata: Mapping[str, ArgMetadata]) -> dict[str, Any]:
    coerced: dict[str, Any] = {}
    for key, value in args.items():
        if key not in metadata:
            continue
        arg_meta = metadata[key]
        coerced[key] = _coerce_value(value, arg_meta.arg_type)
    return coerced


def _coerce_value(value: Any, target_type: type | None) -> Any:
    if target_type is None or value is None:
        return value
    origin = getattr(target_type, "__origin__", target_type)
    if origin is list:
        elem_type = target_type.__args__[0] if getattr(target_type, "__args__", None) else str
        if isinstance(value, str):
            value = value.split(",")
        if not isinstance(value, (list, tuple)):
            value = [value]
        return [elem_type(v) for v in value]
    if target_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)
    try:
        return target_type(value)
    except Exception:
        return value


def _extract_action_type(action: argparse.Action) -> type | None:
    if isinstance(action, (_StoreTrueAction, _StoreFalseAction)):
        return bool
    if action.nargs in ("+", "*"):
        return list
    return action.type


def _action_type_name(action: argparse.Action) -> str:
    name = action.__class__.__name__.lstrip("_").lower()
    if "storetrue" in name:
        return "store_true"
    if "storefalse" in name:
        return "store_false"
    if "storeconst" in name:
        return "store_const"
    if "appendconst" in name:
        return "append_const"
    if "append" in name:
        return "append"
    if "count" in name:
        return "count"
    return "store"


def _spec_to_cmdline(
    spec: ActionSpec, argval: Any, skip_defaults: bool, list_sep: str | None = None
) -> list[str]:
    if not spec.option_strings:
        return []
    option = spec.option_strings[0]

    if spec.action_type in {"store_true", "store_false", "store_const"}:
        trigger = spec.const
        if argval == trigger and (not skip_defaults or argval != spec.default):
            return [option]
        return []

    if spec.action_type == "store" and spec.nargs == 0:
        # argparse.BooleanOptionalAction ("--x" / "--no-x"): takes no value token
        if skip_defaults and argval == spec.default:
            return []
        if argval:
            return [option]
        negative = next((o for o in spec.option_strings if o.startswith("--no-")), None)
        return [negative] if negative else []

    if spec.action_type == "count":
        count = int(argval or 0)
        default_count = int(spec.default or 0)
        if skip_defaults and count == default_count:
            return []
        if count <= 0:
            return []
        return [option] * count

    if spec.nargs in ("+", "*"):
        if skip_defaults and argval == spec.default:
            return []
        if not argval:
            return []
        values = _ensure_iterable(argval)

        if list_sep is not None:
            return [option, list_sep.join(str(v) for v in values)]

        return [option, *[str(v) for v in values]]

    if skip_defaults and argval == spec.default:
        return []

    value = str(argval)
    if _LOOKS_LIKE_OPTION.match(value):
        # argparse would read a separate "--x" token as the next option, so a value
        # that starts with "-" (e.g. a hybrid pattern "--*-") rides on its flag.
        return [f"{option}={value}"]
    return [option, value]


def _ensure_iterable(value: Any) -> Iterable[Any]:
    if isinstance(value, (list, tuple)):
        return value
    return [value]


__all__ = [
    "ActionSpec",
    "ArgMetadata",
    "build_cmdline_args",
    "extract_default_args",
    "get_action_specs",
    "get_arg_metadata",
]
