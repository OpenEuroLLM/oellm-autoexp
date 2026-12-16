"""Data builders of the optional capeval parts for prepare_capeval_data.py (``--only bfcl_mt,toolenv,planning``).
Each part module exposes ``DATA_BUILDERS = {name: fn(out_dir: Path, args) -> None}``."""

from __future__ import annotations


def builders(args) -> dict:
    out = {}
    for mod in ("bfcl_mt", "agentic"):
        try:
            m = __import__(f"{__package__}.{mod}", fromlist=["DATA_BUILDERS"])
        except ImportError:
            continue
        for name, fn in getattr(m, "DATA_BUILDERS", {}).items():
            out[name] = (lambda fn=fn: fn(args.out, args))
    return out
