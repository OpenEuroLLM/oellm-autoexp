#!/usr/bin/env python3
"""Tiny random oellm_ambitious HF exports for the llama.cpp parity tests (CPU).

Every layer kind of the 84B main run at tiny size, in the pattern of scripts/posttrain/gpu_tests/tiny_ambitious_args.sh
('*ENLELVE*ELNELVE': attention, MoE, Engram, CKDA, V layers reading the KV of attention 0 / 8), with the main run's
options: mHC-4, gated NoPE XSA attention with qk-norm and GQA, page_maxpool sparse attention config, CKDA (signed gate,
beta up to 2), MoE (sigmoid router + expert bias, shared expert, pab), Engram (orders 2-4, token map, sign hash,
per-stream learned gates), V-layer residual gates. The full 262,144 vocabulary, so the real tokenizer applies.

    python scripts/llamacpp/make_tiny_hf.py <out dir> [--fp8]

Reuses oellm_autoexp.hf_export.vllm_parity.build_tiny (random init of the HF classes, save_pretrained).
"""

import argparse
import json
import shutil
from pathlib import Path

from oellm_autoexp.hf_export import vllm_parity as vp

PATTERN = "*ENLELVE*ELNELVE"
KIND = {"*": "attention", "E": "moe", "N": "engram", "L": "ckda", "V": "kvshare", "-": "mlp"}
TOKENIZER = Path.home() / ".cache/oellm/tokenizers/tokenizer-256k-agent"

# the 84B export's sparse_attention (page_maxpool, per KV group, page 64, window 512, top 32): dense up to 2,624 tokens
SPARSE = {"page_sparse_selector": "page_maxpool", "page_sparse_page": 64, "page_sparse_topk": 32,
          "page_sparse_window": 512, "page_sparse_sink_pages": 1, "page_sparse_select_block": 1,
          "page_sparse_select_score": "first", "page_sparse_per_group": True, "page_sparse_compress": 4}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fp8", action="store_true", help="routed experts as E4M3 tiles (like the 84B export)")
    ap.add_argument("--vocab", type=int, default=262144)
    ap.add_argument("--pattern", default=PATTERN)
    ap.add_argument("--no-sparse", action="store_true")
    ap.add_argument("--aligned", action="store_true",
                    help="quantization-friendly sizes like the 84B (Engram rows of 64, expert width 256)")
    args = ap.parse_args()

    blocks = [KIND[c] for c in args.pattern]
    orig = vp.tiny_config

    def cfg(**kw):
        c = orig(**kw)
        c["vocab_size"] = args.vocab
        if not args.no_sparse:
            c["sparse_attention"] = dict(SPARSE)
        if args.aligned:
            c.update(engram_embed_dim=64, moe_intermediate_size=256, shared_expert_intermediate_size=256)
        return c

    vp.tiny_config = cfg
    out = Path(args.out)
    d = vp.build_tiny(out, residual="mhc", sign_hash=True, quantile=False, pab=True, blocks=blocks,
                      token_map=True, expert_fp8=args.fp8, engram_gates=vp._BRANCH_GATES)
    c = json.loads((d / "config.json").read_text())
    kv = sorted(int(i) for i in c["kv_share_sources"])
    c["kv_share_res_gate"] = {str(i): g for i, g in zip(kv, (-3.03, 0.6, -1.6, 0.35))}  # the 84B's are negative
    (d / "config.json").write_text(json.dumps(c, indent=1))
    if args.vocab == 262144:
        for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
                  "added_tokens.json"):
            if (TOKENIZER / f).exists():
                shutil.copy2(TOKENIZER / f, d / f)
    print(f"built {d}")


if __name__ == "__main__":
    main()
