#!/bin/sh
# Metal vs Vulkan (MoltenVK) performance on a real game, through the "Run a game headless" tool
# (src/tests/video_core/metal/t8_game_run.cpp). Opens a window while it runs.
#
#   METAL_GAME_ROM=<path> docs/metal-renderer/bench.sh [output directory]
#
# SCALES, REPS, FRAMES, WARMUP and LIMIT override the defaults below. Uses ./build, so build it
# first (PLAN.md section 7). Keep the machine otherwise idle and the window uncovered.
set -eu
: "${METAL_GAME_ROM:?set METAL_GAME_ROM to the game to run}"
build=$(cd "$(dirname "$0")/../../build" && pwd)
out=${1:-$build/bench}
scales=${SCALES:-"1 2 4"}
reps=${REPS:-3}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$build"

run() { # api scale name
    echo "== $3"
    env DYLD_LIBRARY_PATH="$build/externals/MoltenVK/MoltenVK/dynamic/dylib/macOS" \
        METAL_GAME_USER="$out/user_$3" METAL_GAME_OUT="$out/$3" METAL_GAME_API="$1" \
        METAL_GAME_SCALE="$2" METAL_GAME_PRESENT=800x960 METAL_GAME_WINDOW=1 METAL_GAME_BENCH=1 \
        METAL_GAME_FRAMES="${FRAMES:-5400}" METAL_GAME_WARMUP="${WARMUP:-300}" \
        METAL_GAME_LIMIT="${LIMIT:-0}" \
        perl -e 'alarm 900; exec @ARGV' ./bin/Release/tests "Run a game headless" |
        grep -E "^$1:" | tee "$out/$3.txt"
}

# One discarded run per backend fills the macOS shader cache.
for api in metal vulkan; do run $api 1 "cold_$api"; done
for scale in $scales; do
    rep=1
    while [ "$rep" -le "$reps" ]; do
        for api in metal vulkan; do run $api "$scale" "${api}_x${scale}_r${rep}"; done
        rep=$((rep + 1))
    done
done
