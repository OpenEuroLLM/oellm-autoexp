#!/usr/bin/env bash
# The release Q4 recipe of the oellm-ambitious GGUF (docs/nucleus_hybrid_posttraining/int4_qat.md §5, llama_cpp.md §3):
#   routed experts (ffn_{gate,up,down}_exps)  Q4_K_M's own rules: Q4_K, ffn_down_exps of the use_more_bits layers Q6_K
#   Engram lookup tables (engram_table.<l>)   Q4_0 (64-wide rows: no K-quants; Q4_0 = Q5_0 = Q8_0 in loss, -10 GB)
#   every other matrix                        Q8_0: attention / V layers, CKDA, shared experts, dense MLP, Engram
#                                             key / value projections, token embedding, output head, an MTP / nextn
#                                             head if the converter ever emits one
#   kept as converted (quantizer rules)       norms, router (ffn_gate_inp), expert bias, mHC, Engram norms / conv /
#                                             sign rows / gates, CKDA conv1d, 1-D tensors
# Measured on the 84B (int4_qat.md §2): +0.0033 nats vs +0.0073 for the stock Q4_K_M.
#
#   scripts/llamacpp/quantize_ship.sh <in.gguf (bf16/f32)> <out.gguf> [threads]
# Env: LLAMA_BIN (default submodules/llama.cpp/build-cpu/bin), ENGRAM_TYPE (default q4_0).
#
# --tensor-type takes a regex (std::regex_search on the tensor name, first matching pattern wins, CLI order); a
# matched tensor skips the Q4_K_M rules. So: Engram tables first, then everything that is not a routed expert
# tensor ('_exps.' negative lookahead) -> Q8_0; the routed experts match nothing and keep the stock Q4_K_M rules.
# Tensors the quantizer never quantizes are not affected by a match.
set -euo pipefail
IN=${1:?input GGUF (bf16 or f32)}
OUT=${2:?output GGUF}
T=${3:-$(nproc)}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BIN=${LLAMA_BIN:-$ROOT/submodules/llama.cpp/build-cpu/bin}
exec "$BIN/llama-quantize" \
  --tensor-type "engram_table\.=${ENGRAM_TYPE:-q4_0}" \
  --tensor-type '^(?!.*_exps\.).*=q8_0' \
  --token-embedding-type q8_0 \
  --output-tensor-type q8_0 \
  "$IN" "$OUT" Q4_K_M "$T"
