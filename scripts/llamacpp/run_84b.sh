#!/usr/bin/env bash
# The 84B ambitious export through llama.cpp: convert -> quantize -> KL divergence / perplexity against BF16 ->
# greedy generations against HF. PREPARED, NOT RUN: needs a node with >= 400 GB RAM (the BF16 base, 327 GB, is read
# through mmap; the quantized files are 90-175 GB) and ~1 TB of free disk. See docs/nucleus_hybrid_posttraining/llama_cpp.md.
#
#   scripts/llamacpp/run_84b.sh <step> ...      steps: build | convert | quantize | kld | hf_greedy | all
#
# Env:
#   EXPORT  HF export dir   (default: the 105000 export on MN5 scratch)
#   OUT     output dir      (BF16 327 GB + Q8_0 174 GB + Q4_K_M variants 96-136 GB each)
#   TEXT    evaluation text (plain text; default: the HF export's README-free valid subset passed by the caller)
#   KIND    cpu | cuda      (llama.cpp build; cuda offloads the dense part with NGL, experts stay on CPU unless NCMOE=0)
#   PY      python with torch, safetensors, sentencepiece, numpy (the training image's python works:
#           singularity exec --env PYTHONPATH=... $IMAGE python)
set -euo pipefail
STEP=${1:-all}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LC=$ROOT/submodules/llama.cpp
EXPORT=${EXPORT:-/gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_105000}
OUT=${OUT:?set OUT to a directory with ~1 TB free}
KIND=${KIND:-cuda}
BIN=$LC/build-$KIND/bin
PY=${PY:-python}
T=${THREADS:-$(nproc)}
NGL=${NGL:-99}          # dense layers on the GPU(s)
NCMOE=${NCMOE:-999}     # MoE expert tensors of this many layers kept on the CPU (llama.cpp --n-cpu-moe)
CTX=${CTX:-2048}        # below the page-sparse threshold (2,624 tokens): dense attention is exact
CHUNKS=${CHUNKS:-64}
mkdir -p "$OUT"

build() {
  # MN5: module load cmake/3.30.5 gcc/13.2.0 CUDA/12.8 ; CUDA arch 90 (H100)
  if [ "$KIND" = cuda ]; then
    cmake -S "$LC" -B "$LC/build-cuda" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-90} \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    cmake --build "$LC/build-cuda" -j "$T" --target llama-perplexity llama-quantize llama-completion llama-bench llama-server
  else
    KIND=cpu "$ROOT/scripts/llamacpp/build.sh" cpu
  fi
  "${CXX:-g++}" -O2 -std=c++17 -Wno-deprecated-declarations -I"$LC/include" -I"$LC/ggml/include" \
    "$ROOT/scripts/llamacpp/llama_logits.cpp" -L"$BIN" -lllama -lggml -lggml-base -fopenmp -Wl,-rpath,"$BIN" -o "$BIN/llama_logits"
}

convert() {
  # fp8 experts are dequantized to BF16 as the HF model does; one tensor per Engram lookup table (peak RAM ~20 GB)
  [ -f "$OUT/amb84b-bf16.gguf" ] || $PY "$LC/convert_hf_to_gguf.py" "$EXPORT" --outtype bf16 --outfile "$OUT/amb84b-bf16.gguf"
}

quantize() {
  local q=$BIN/llama-quantize
  # Q8_0 everywhere (reference quant); Q4_K_M with the Engram tables at Q8_0 (default pick: 136 GB), Q5_0 (Q4_K_M's own
  # fallback for 64-wide rows) and Q4_0 (smallest); Q4_0 everywhere
  [ -f "$OUT/amb84b-Q8_0.gguf" ]          || $q "$OUT/amb84b-bf16.gguf" "$OUT/amb84b-Q8_0.gguf" Q8_0 "$T"
  [ -f "$OUT/amb84b-Q4_K_M-eq8.gguf" ]    || $q --tensor-type engram_table=q8_0 "$OUT/amb84b-bf16.gguf" "$OUT/amb84b-Q4_K_M-eq8.gguf" Q4_K_M "$T"
  [ -f "$OUT/amb84b-Q4_K_M.gguf" ]        || $q "$OUT/amb84b-bf16.gguf" "$OUT/amb84b-Q4_K_M.gguf" Q4_K_M "$T"
  [ -f "$OUT/amb84b-Q4_K_M-eq4.gguf" ]    || $q --tensor-type engram_table=q4_0 "$OUT/amb84b-bf16.gguf" "$OUT/amb84b-Q4_K_M-eq4.gguf" Q4_K_M "$T"
  [ -f "$OUT/amb84b-Q4_0.gguf" ]          || $q "$OUT/amb84b-bf16.gguf" "$OUT/amb84b-Q4_0.gguf" Q4_0 "$T"
  ls -la "$OUT"/*.gguf
}

kld() {
  : "${TEXT:?set TEXT to a plain-text evaluation file}"
  local ppl=("$BIN/llama-perplexity" -f "$TEXT" -c "$CTX" -b "$CTX" --chunks "$CHUNKS" -t "$T" -ngl "$NGL" --n-cpu-moe "$NCMOE")
  [ -f "$OUT/base.kld" ] || "${ppl[@]}" -m "$OUT/amb84b-bf16.gguf" --kl-divergence-base "$OUT/base.kld" 2>&1 | tee "$OUT/bf16.ppl.log"
  for v in Q8_0 Q4_K_M-eq8 Q4_K_M Q4_K_M-eq4 Q4_0; do
    "${ppl[@]}" -m "$OUT/amb84b-$v.gguf" --kl-divergence-base "$OUT/base.kld" --kl-divergence 2>&1 | tee "$OUT/$v.kld.log" | grep -E "Mean PPL\(Q\)|Mean +KLD|Same top p"
  done
}

hf_greedy() {
  # HF (BF16 on the node's GPUs, the export's own placement: Engram tables pinned in host memory, 160 GB) against the
  # llama.cpp Q8_0 / Q4 files on the CPU (mmap; the BF16 file next to HF's host tables would exceed 512 GB):
  # teacher-forced logits and greedy continuations of the parity prompts
  for v in Q8_0 Q4_K_M-eq8; do
    LLAMA_NGL=0 $PY "$ROOT/scripts/llamacpp/parity.py" "$EXPORT" "$OUT/amb84b-$v.gguf" --hf-dtype bfloat16 --device-map auto \
      --gen 32 --chunks 512 --bin "$BIN/llama_logits" --json "$OUT/hf_vs_$v.json"
  done
}

case $STEP in
  build) build ;; convert) convert ;; quantize) quantize ;; kld) kld ;; hf_greedy) hf_greedy ;;
  all) build; convert; quantize; kld; hf_greedy ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
