#!/usr/bin/env bash
# usage: build_llama_bench.sh [commit] [dest]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${LLAMA_REPO:-$HOME/src/llama.cpp}
COMMIT=${1:-8e0ada4d3a1fd96d24d327634b6e03d0172760a8}
SHORT=${COMMIT:0:9}
DEST=${2:-$HOME/.cache/weights-lab/llama.cpp-$SHORT}
CUDA=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="$CUDA/bin:$PATH"

if [ ! -f "$DEST/SOURCE_COMMIT" ]; then
  [ ! -e "$DEST" ] || { echo "$DEST exists and is not a build from this script" >&2; exit 1; }
  mkdir -p "$(dirname "$DEST")"
  TMP=$(mktemp -d "$DEST.tmp.XXXXXX")
  git -C "$REPO" archive "$COMMIT" | tar -x -C "$TMP"
  patch -d "$TMP" -p1 < "$HERE/llama-bench-shard.patch"
  echo "$COMMIT" > "$TMP/SOURCE_COMMIT"
  sha256sum "$HERE/llama-bench-shard.patch" | cut -d' ' -f1 > "$TMP/PATCH_SHA256"
  mv -T "$TMP" "$DEST" || { echo "$DEST appeared during the build; left $TMP" >&2; exit 1; }
fi

cd "$DEST"
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" -DGGML_NATIVE=ON -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DLLAMA_BUILD_INFO_COMMIT="$SHORT" > build.cmake.log 2>&1
MAX_JOBS=4 nice cc-build-run -- cmake --build build -j 4 --target llama-bench llama-server llama-quantize llama-imatrix > build.log 2>&1
ldd build/bin/llama-bench | grep -q "$DEST/build/bin/libllama" || { echo "rpath does not point into $DEST" >&2; exit 1; }
echo "BUILD_DONE $DEST/build/bin/llama-bench"
