#!/bin/sh
# A/B of the Metal performance experiment toggles (shader/generator/metal_experiment.h) against
# Vulkan, through the "Run a game headless" tool. Opens a window while it runs.
#
#   METAL_GAME_ROM=<path> docs/metal-renderer/experiments.sh [output directory]
#
# SCALE (default 4) and REPS (default 3) override the defaults. Each configuration first gets one
# discarded run: a toggle changes the MSL source, so its first run misses the macOS shader cache.
set -eu
: "${METAL_GAME_ROM:?set METAL_GAME_ROM to the game to run}"
build=$(cd "$(dirname "$0")/../../build" && pwd)
out=${1:-$build/experiments}
scale=${SCALE:-4}
reps=${REPS:-3}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$build"

run() { # config name
    api=metal; fm=0; fx=0; ft=0
    case $1 in
        fastmath) fm=1 ;; fixedmerger) fx=1 ;; floattev) ft=1 ;;
        all) fm=1; fx=1; ft=1 ;; vulkan) api=vulkan ;;
    esac
    echo "== $2"
    rm -rf "$out/user_$2"
    env DYLD_LIBRARY_PATH="$build/externals/MoltenVK/MoltenVK/dynamic/dylib/macOS" \
        AZAHAR_MTL_EXP_FAST_MATH=$fm AZAHAR_MTL_EXP_FIXED_MERGER=$fx AZAHAR_MTL_EXP_FLOAT_TEV=$ft \
        METAL_GAME_USER="$out/user_$2" METAL_GAME_OUT="$out/$2" METAL_GAME_API=$api \
        METAL_GAME_SCALE="$scale" METAL_GAME_PRESENT=800x960 METAL_GAME_WINDOW=1 METAL_GAME_BENCH=1 \
        METAL_GAME_FRAMES=5400 METAL_GAME_WARMUP=300 METAL_GAME_LIMIT=0 \
        perl -e 'alarm 900; exec @ARGV' ./bin/Release/tests "Run a game headless" |
        grep -E "^$api:" | tee "$out/$2.txt"
    rm -rf "$out/user_$2"
}

configs="base fastmath fixedmerger floattev all vulkan"
for c in $configs; do run $c "warm_$c"; done
rep=1
while [ "$rep" -le "$reps" ]; do
    for c in $configs; do run $c "${c}_r${rep}"; done
    rep=$((rep + 1))
done
