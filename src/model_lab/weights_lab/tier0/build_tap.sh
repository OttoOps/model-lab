#!/usr/bin/env bash
# usage: build_tap.sh [commit] [dest]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${LLAMA_REPO:-$HOME/src/llama.cpp}
COMMIT=${1:-8e0ada4d3a1fd96d24d327634b6e03d0172760a8}
SHORT=${COMMIT:0:9}
SRC_SHA=$(cat "$HERE/tap/tap.cpp" "$HERE/tap/CMakeLists.txt" | sha256sum | cut -c1-12)
DEST=${2:-$HOME/.cache/weights-lab/llama-tap-$SHORT-$SRC_SHA}
CUDA=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="$CUDA/bin:$PATH"

if [ ! -f "$DEST/SOURCE_COMMIT" ]; then
  [ ! -e "$DEST" ] || { echo "$DEST exists and is not a build from this script" >&2; exit 1; }
  mkdir -p "$(dirname "$DEST")"
  TMP=$(mktemp -d "$DEST.tmp.XXXXXX")
  git -C "$REPO" archive "$COMMIT" | tar -x -C "$TMP"
  mkdir "$TMP/tools/tap"
  cp "$HERE/tap/tap.cpp" "$HERE/tap/CMakeLists.txt" "$TMP/tools/tap/"
  echo 'add_subdirectory(tap)' >> "$TMP/tools/CMakeLists.txt"
  echo "$COMMIT" > "$TMP/SOURCE_COMMIT"
  echo "$SRC_SHA" > "$TMP/TAP_SOURCE_SHA"
  mv -T "$TMP" "$DEST" || { echo "$DEST appeared during the build; left $TMP" >&2; exit 1; }
fi

cd "$DEST"
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" -DGGML_NATIVE=ON -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DLLAMA_BUILD_INFO_COMMIT="$SHORT" > build.cmake.log 2>&1
MAX_JOBS=4 nice cc-build-run -- cmake --build build -j 4 --target llama-tap > build.log 2>&1
ldd build/bin/llama-tap > build.ldd.txt
grep -q "$DEST/build/bin/libllama" build.ldd.txt || { echo "rpath does not point into $DEST" >&2; exit 1; }
CUDA_VISIBLE_DEVICES= build/bin/llama-tap selftest
echo "BUILD_DONE $DEST/build/bin/llama-tap"
