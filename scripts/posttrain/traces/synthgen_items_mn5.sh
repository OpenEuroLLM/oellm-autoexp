#!/bin/bash
# Item files of synthgen_tranche1.yaml that items_v0 (build_synth_items.py) does not hold
# (docs/nucleus_hybrid_posttraining/synthgen_mn5.md). CPU only, seconds per file.
#
#   bash scripts/posttrain/traces/synthgen_items_mn5.sh tool        # on MN5 (login), from the synced snapshot
#   bash scripts/posttrain/traces/synthgen_items_mn5.sh longctx     # on the WORKSTATION (internet), streams to MN5
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=${OUT:-/gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_items}
case "${1:?tool | longctx}" in
  tool)
    PY=${PY:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/autoexp_env/bin/python}
    mkdir -p "$OUT"
    # mock-domain function calling only (--sim 0: no teacher-designed scenarios)
    PYTHONPATH=. "$PY" scripts/posttrain/traces/tool_traces.py fc-pool --n 20000 --sim 0 --seed 0 --out "$OUT/fc_items.jsonl"
    PYTHONPATH=. "$PY" scripts/posttrain/traces/tool_traces.py sessions --n 12000 --seed 0 --out "$OUT/sessions_env.jsonl"
    PYTHONPATH=. "$PY" scripts/posttrain/traces/tool_traces.py sessions --n 12000 --seed 1 --out "$OUT/sessions_pi.jsonl"
    wc -l "$OUT"/*.jsonl ;;
  longctx)
    # FinePDFs documents of 8k-56k tokens (<= 60k context with the questions), streamed straight to MN5
    # (the workstation disk is tight); the trailing "N docs -> ..." line is filtered out
    python scripts/posttrain/traces/synth_data.py lc-docs --langs eng_Latn --per-lang "${N_DOCS:-3000}" \
      --min-tokens 8000 --max-tokens 56000 --files "${N_FILES:-60}" --seed 0 --out /dev/stdout |
      grep '^{' | ssh marenostrum_new "mkdir -p $OUT && cat > $OUT/longctx_docs.jsonl.part && \
        mv $OUT/longctx_docs.jsonl.part $OUT/longctx_docs.jsonl && wc -l $OUT/longctx_docs.jsonl" ;;
esac
