#!/usr/bin/env bash
# Build the llama.cpp fork (submodules/llama.cpp, branch oellm/ambitious) and the parity helper llama_logits.
#   scripts/llamacpp/build.sh [cpu|cuda]        -> submodules/llama.cpp/build-<kind>/bin
set -euo pipefail
KIND=${1:-cpu}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LC=$ROOT/submodules/llama.cpp
B=$LC/build-$KIND
CUDA=OFF; [ "$KIND" = cuda ] && CUDA=ON
NINJA=$(command -v /usr/bin/ninja || command -v ninja)
cmake -S "$LC" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=$CUDA \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF ${CC:+-DCMAKE_C_COMPILER=$CC} ${CXX:+-DCMAKE_CXX_COMPILER=$CXX} >/dev/null
cmake --build "$B" -j "${JOBS:-12}" --target llama-completion llama-cli llama-perplexity llama-quantize llama-eval-callback llama-server
CXXB=$(command -v "${CXX:-g++}")
# the linker next to the compiler (a conda ld in PATH lacks the system libgomp symbols)
PATH="$(dirname "$CXXB"):$PATH" "$CXXB" -O2 -std=c++17 -Wno-deprecated-declarations -I"$LC/include" -I"$LC/ggml/include" \
  "$ROOT/scripts/llamacpp/llama_logits.cpp" -L"$B/bin" -lllama -lggml -lggml-base -fopenmp -Wl,-rpath,"$B/bin" -o "$B/bin/llama_logits"
echo "built $B/bin"
