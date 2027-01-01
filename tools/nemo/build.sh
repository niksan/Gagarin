#!/usr/bin/env bash
# Build the matching NCX compiler sources and Python service from an isolated
# checkout. Keep its GPU headers out of the Qwen4 and Muse include paths.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
build="$root/build/nemo"
rev=0ad1f3d24c201765f14a0946cff9b4547b2c0daf
src="$build/source"
repo=https://github.com/Niko1221/Strata.git

if [[ ! -d "$src/.git" ]]; then
    git init -q "$src"
    git -C "$src" remote add origin "$repo"
    git -C "$src" sparse-checkout init --cone
    git -C "$src" sparse-checkout set engine/src/{nemochonk,image/vae,platform,quant,spec} \
        engine/include engine/third_party/{stb,zstd-dec,ggml} terminal/{serve,tools,strata_control,strata_cli,data}
fi
if ! git -C "$src" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$src" fetch --no-tags --depth=1 --filter=blob:none origin "$rev"
fi
if [[ $(git -C "$src" rev-parse --verify HEAD 2>/dev/null || true) != "$rev" ]]; then
    git -C "$src" checkout --quiet --detach "$rev"
fi
git -C "$src" diff --quiet "$rev" -- || { echo "Modified NCX sources in $src. Check them before rebuilding." >&2; exit 1; }

cmake -S "$src/engine/src/nemochonk" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build "$build" --target ncx -j "${JOBS:-2}"
