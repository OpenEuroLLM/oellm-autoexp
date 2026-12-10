#!/usr/bin/env python3
"""Tiny random oellm_ambitious exports for the speculative-decoding checks (vllm_parity.build_tiny, the layer
mix of the RL GPU test: attention, CKDA, MoE, Engram with per-stream gates, V layers, mHC-4), with a wide
router (router_std 2: no top-k flips from bf16 noise, so decode / prefill / verify numerics agree) and a
randomly initialised MTP depth (attention + MoE, the oellm_ambitious_mtp layout) so the MTP drafter path loads.

    python make_spec_tiny.py <out dir>      -> <out>/spec_bf16 (and the same tensors + mtp.* in its own shard)
                                               <out>/spec_dense: the same weights with top-k = all experts

spec_dense exists for logprob checks: a random tiny model's router saturates (several sigmoid scores round to
1.0), so the decode and prefill paths -- whose router logits differ in the last fp32 bit -- pick different top-k
sets at a few positions and their logprobs then differ by up to ~10 nats (seen with and without speculative
decoding). With every expert routed there is no discrete choice left, and decode, verify and prefill logprobs
must agree to fp32 noise.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from oellm_autoexp.hf_export import vllm_parity as vp

BLOCKS = ["attention", "moe", "engram", "ckda", "moe", "kvshare", "moe", "attention", "moe", "ckda", "moe",
          "kvshare", "moe"]


def add_random_mtp(d: Path, src_attn: int, src_moe: int, seed: int = 1) -> None:
    """mtp.layers.0.{enorm,hnorm,eh_proj,final_layernorm} + blocks.0 (attention) / blocks.1 (moe), the blocks'
    tensors shaped like the export's layers src_attn / src_moe and re-randomised."""
    sd = {}
    for f in sorted(d.glob("*.safetensors")):
        sd.update(load_file(f))
    cfg = json.loads((d / "config.json").read_text())
    h = cfg["hidden_size"]
    g = torch.Generator().manual_seed(seed)
    out = {}
    for j, src in enumerate((src_attn, src_moe)):
        pre = f"model.layers.{src}."
        for k, v in sd.items():
            if not k.startswith(pre):
                continue
            new = f"mtp.layers.0.blocks.{j}." + k[len(pre):]
            if v.is_floating_point() and v.dtype != torch.float8_e4m3fn:
                if k.endswith(("norm.weight", "layernorm.weight")):
                    out[new] = v.clone()
                else:
                    out[new] = (v.float() + 0.02 * torch.randn(v.shape, generator=g)).to(v.dtype)
            else:
                out[new] = v.clone()
    for name in ("enorm", "hnorm", "final_layernorm"):
        out[f"mtp.layers.0.{name}.weight"] = torch.ones(h, dtype=torch.bfloat16)
    out["mtp.layers.0.eh_proj.weight"] = (0.05 * torch.randn(h, 2 * h, generator=g)).to(torch.bfloat16)
    save_file(out, str(d / "model-mtp.safetensors"))
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        j = json.loads(idx.read_text())
        j["weight_map"].update({k: "model-mtp.safetensors" for k in out})
        idx.write_text(json.dumps(j, indent=1))
    cfg["mtp_num_layers"] = 1
    cfg["mtp_block_types"] = ["attention", "moe"]
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"added {len(out)} mtp tensors")


def main() -> int:
    out = Path(sys.argv[1])
    d = vp.build_tiny(out / "spec_bf16", residual="mhc", sign_hash=True, quantile=False, pab=True, blocks=BLOCKS,
                      expert_fp8=False, engram_gates=vp._BRANCH_GATES, router_std=2.0)
    cfg = json.loads((d / "config.json").read_text())
    cfg["kv_share_res_gate"] = {"5": 0.35, "11": 0.6}
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    tok = Path(os.environ.get("OELLM_AGENT_TOKENIZER",
                              "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent"))
    for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        if (tok / f).exists():
            shutil.copy2(tok / f, d / f)
    add_random_mtp(d, src_attn=0, src_moe=1)
    dense = out / "spec_dense"
    dense.mkdir(exist_ok=True)
    for f in d.iterdir():
        if f.name != "config.json" and not (dense / f.name).exists():
            os.symlink(f.resolve(), dense / f.name)
    cfg = json.loads((d / "config.json").read_text())
    cfg["num_experts_per_tok"] = cfg["num_experts"]
    (dense / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"built {d} and {dense}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
