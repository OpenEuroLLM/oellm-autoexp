#!/usr/bin/env python3
"""The trainer's first disk weight push (``--rl-vllm-weight-sync disk``, before any RL update) against the HF
export of the same checkpoint: every pushed tensor must exist in the export with the same dtype, shape and
values (bit-exact: both are the exporter's conversion of the same weights), and every export tensor except the
Engram tables (never pushed) must have been pushed. ``model.layers.<i>.v_res_gate`` (the V layers' rho, which
the export keeps in config.json) is checked against the config instead.

    python compare_push_export.py <push dir v000NNN> <hf export dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def read_all(d: Path) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():  # noqa: SIM118
                out[k] = fh.get_tensor(k)
    return out


def main() -> int:
    push, export = Path(sys.argv[1]), Path(sys.argv[2])
    pushed, ref = read_all(push), read_all(export)
    cfg = json.loads((export / "config.json").read_text())
    rho = {str(k): float(v) for k, v in (cfg.get("kv_share_res_gate") or {}).items()}
    bad = []
    for k, t in pushed.items():
        if k.endswith(".v_res_gate"):
            i = k.split(".")[2]
            if i not in rho or abs(float(t) - rho[i]) > 1e-6:
                bad.append(f"{k}: {float(t)} vs config {rho.get(i)}")
            continue
        if k not in ref:
            bad.append(f"{k}: not in the export")
        elif ref[k].dtype != t.dtype or ref[k].shape != t.shape:
            bad.append(f"{k}: {t.dtype}{tuple(t.shape)} vs export {ref[k].dtype}{tuple(ref[k].shape)}")
        elif not torch.equal(ref[k], t):
            bad.append(f"{k}: values differ (max {(ref[k].float() - t.float()).abs().max().item():.3g})")
    missing = [k for k in ref if k not in pushed and not k.endswith(".mixer.table")]
    for k in missing:
        bad.append(f"{k}: in the export, not pushed")
    print(f"COMPARE_PUSH pushed {len(pushed)} export {len(ref)} rho {len(rho)}")
    for b in bad[:40]:
        print("COMPARE_PUSH FAIL", b)
    print("COMPARE_PUSH", "PASS" if not bad else f"FAIL ({len(bad)} problems)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
