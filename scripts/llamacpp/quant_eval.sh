#!/usr/bin/env bash
# Quantization quality of an oellm-ambitious GGUF: KL divergence / top-1 agreement / perplexity of quantized variants
# against the f32 (or bf16) GGUF, with llama-perplexity's --kl-divergence on a fixed text.
#   scripts/llamacpp/quant_eval.sh <base.gguf> <text file> <out dir> [ctx=512] [chunks=16]
# Variants: Q8_0, Q6_K, Q4_K_M, Q4_0, Q4_K_M with the Engram tables at Q8_0 / Q4_0 / F16 (ENGRAM_TYPES), the release
# recipe 'ship' (quantize_ship.sh: experts Q4_K_M, other matrices Q8_0, Engram Q4_0), and the base with an F16 / Q8_0
# KV cache. Env: LLAMA_BIN (default build-cpu/bin), THREADS, VARIANTS (space separated subset).
set -euo pipefail
BASE=$1 TEXT=$2 OUT=$3 CTX=${4:-512} CHUNKS=${5:-16}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BIN=${LLAMA_BIN:-$ROOT/submodules/llama.cpp/build-cpu/bin}
T=${THREADS:-8}
mkdir -p "$OUT"
VARIANTS=${VARIANTS:-"Q8_0 Q6_K Q4_K_M Q4_0 Q4_K_M+eg_q8_0 Q4_K_M+eg_q4_0 Q4_K_M+eg_f16 ship kv_f16 kv_q8_0"}

PPL=("$BIN/llama-perplexity" -f "$TEXT" -c "$CTX" --chunks "$CHUNKS" -b "$CTX" -t "$T" -ngl "${NGL:-0}")
"${PPL[@]}" -m "$BASE" -ctk f32 -ctv f32 --kl-divergence-base "$OUT/base.kld" > "$OUT/base.log" 2>&1
grep -E "Final estimate" "$OUT/base.log" | sed 's/^/base: /'

for v in $VARIANTS; do
  m=$BASE kv=(-ctk f32 -ctv f32)
  case $v in
    kv_f16)  kv=(-ctk f16 -ctv f16) ;;
    kv_q8_0) kv=(-ctk q8_0 -ctv q8_0 -fa on) ;;
    ship)
      m=$OUT/ship.gguf
      [ -f "$m" ] || LLAMA_BIN=$BIN "$ROOT/scripts/llamacpp/quantize_ship.sh" "$BASE" "$m" "$T" > "$OUT/ship.quant.log" 2>&1 ;;
    *+eg_*)
      q=${v%%+*} eg=${v##*+eg_}
      m=$OUT/$v.gguf
      [ -f "$m" ] || "$BIN/llama-quantize" --tensor-type "engram_table=$eg" "$BASE" "$m" "$q" "$T" > "$OUT/$v.quant.log" 2>&1 ;;
    *)
      m=$OUT/$v.gguf
      [ -f "$m" ] || "$BIN/llama-quantize" "$BASE" "$m" "$v" "$T" > "$OUT/$v.quant.log" 2>&1 ;;
  esac
  "${PPL[@]}" -m "$m" "${kv[@]}" --kl-divergence-base "$OUT/base.kld" --kl-divergence > "$OUT/$v.log" 2>&1
  size=$(du -b "$m" | cut -f1)
  ppl=$(grep -E "^Mean PPL\(Q\)" "$OUT/$v.log" | awk '{print $4, $5, $6}' | head -1)
  kld=$(grep -E "^Mean +KLD:" "$OUT/$v.log" | awk '{print $3, $4, $5}')
  top=$(grep -E "^Same top p:" "$OUT/$v.log" | awk '{print $4, $5, $6}')
  echo "$v size=$size ppl=$ppl kld=$kld top1=$top"
done | tee "$OUT/summary.txt"
