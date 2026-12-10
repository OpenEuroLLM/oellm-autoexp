#!/usr/bin/env python3
"""Tiny random oellm_ambitious exports for the vLLM refit GPU test (oellm_autoexp.hf_export.vllm_parity.build_tiny):
mHC-4, attention, CKDA, MoE (expert bias, pab), Engram (sign hash, the main run's per-stream gates) and an
inserted V layer with its learned residual gate rho; bf16 and fp8 (E4M3 tiles) routed experts.

    python make_tiny_exports.py <out dir>      -> <out>/vlayer_bf16, <out>/vlayer_fp8
"""

import json
import os
import shutil
import sys
from pathlib import Path

from oellm_autoexp.hf_export import vllm_parity as vp

BLOCKS = ["attention", "moe", "engram", "ckda", "moe", "kvshare", "moe", "attention", "moe", "ckda", "moe",
          "kvshare", "moe"]
out = Path(sys.argv[1])
for name, fp8 in (("vlayer_bf16", False), ("vlayer_fp8", True)):
    d = vp.build_tiny(out / name, residual="mhc", sign_hash=True, quantile=False, pab=True, blocks=BLOCKS,
                      expert_fp8=fp8, engram_gates=vp._BRANCH_GATES)
    cfg = json.loads((d / "config.json").read_text())
    cfg["kv_share_res_gate"] = {"5": 0.35, "11": 0.6}  # the V layers' rho (a buffer in vLLM, refittable)
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    # vLLM's completions endpoint needs a tokenizer even for token-id prompts: the agent tokenizer (ids < 1024
    # of the tiny vocabulary are real tokens of it)
    tok = Path(os.environ.get("OELLM_AGENT_TOKENIZER",
                              "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent"))
    for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        if (tok / f).exists():
            shutil.copy2(tok / f, d / f)
    print(f"built {d}")
