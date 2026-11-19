#!/bin/bash
# Build the local llama.cpp image used by the Qwen3-Embedding arms (E19 build.sh): tag b9246 (commit 871b0b70) built from
# llama.cpp's own CUDA Dockerfile with the web UI off (Dockerfile here), with upstream PR #27715 backported
# (patches/pr27715_b9246.diff, two edits) -> nfr-llamacpp:b9246-pr27715. CONTROL=1 also builds the unpatched tree as
# nfr-llamacpp:b9246-ctrl (E19's check that a local build equals the official image). CPU only, ~11 min per image.
# The sources are cloned into BUILD (a scratch directory).
# usage: BUILD=/path/to/scratch [CONTROL=1] docker/llama.cpp/build.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:?set BUILD to a scratch directory}
mkdir -p "$BUILD"; cd "$BUILD"
[ -d src ] || git clone -q --depth 1 --branch b9246 https://github.com/ggml-org/llama.cpp src
[ "$(git -C src rev-parse HEAD)" = 871b0b70f81d26494613ad7a9dcb933b1aec4611 ] || { echo "unexpected commit"; exit 1; }
if [ ! -d src_p ]; then cp -a src src_p; git -C src_p apply "$HERE/patches/pr27715_b9246.diff"; fi
git -C src diff --quiet || { echo "control tree is modified"; exit 1; }
git -C src_p diff | diff -q - "$HERE/patches/pr27715_b9246.diff" || { echo "patched tree differs from the saved patch"; exit 1; }
builds="pr27715:src_p"; [ "${CONTROL:-0}" = 1 ] && builds="ctrl:src $builds"
for v in $builds; do
  tag=nfr-llamacpp:b9246-${v%%:*}; dir=${v##*:}
  echo "BUILD_START $tag $(date +%F_%T)"
  docker build --progress=plain -f "$HERE/Dockerfile" --target full -t "$tag" "$dir" > "$BUILD/build_${v%%:*}.log" 2>&1 \
    || { echo "BUILD_FAILED $tag (log $BUILD/build_${v%%:*}.log)"; exit 1; }
  echo "BUILD_OK $tag $(date +%F_%T)"
done
