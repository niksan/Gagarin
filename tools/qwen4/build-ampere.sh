#!/usr/bin/env bash
# Optional Qwen4 single-GPU backend. Keep Gagarin's server, tokenizer and
# model tools, and leave the bundled engine and its build tree intact.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
build="$root/build/qwen4-ampere"
src="$build/source"
repo=https://github.com/Niko1221/Strata.git
rev=0ad1f3d24c201765f14a0946cff9b4547b2c0daf

if [[ ! -d "$src/.git" ]]; then
    git init -q "$src"
    git -C "$src" sparse-checkout init --cone
    git -C "$src" sparse-checkout set engine
fi
if ! git -C "$src" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$src" fetch --no-tags --depth=1 --filter=blob:none "$repo" "$rev"
fi
# Only the tracked, reviewed change below is allowed in our isolated checkout.
patch="$root/tools/qwen4/short-prefill.patch"
target=engine/src/program/generate.cpp
changes=$(git -C "$src" status --porcelain --untracked-files=normal)
if [[ -z "$changes" ]]; then
    git -C "$src" checkout --quiet --detach "$rev"
    git -C "$src" apply "$patch"
elif [[ "$changes" != " M $target" || $(git -C "$src" rev-parse HEAD) != "$rev" ]] ||
     ! git -C "$src" apply --reverse --check "$patch"; then
    echo "Local changes in $src. Check them before rebuilding." >&2
    exit 1
fi
if [[ $(git -C "$src" hash-object "$target") != a455b25893815ee40a47d040157ae4f7b0f6f562 ]]; then
    echo "Unexpected Qwen4 source after applying $patch" >&2
    exit 1
fi
cmake -S "$src/engine" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_WINDOW_MAX_T=64
cmake --build "$build" --target strata -j "${JOBS:-2}"
