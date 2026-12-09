#!/bin/sh
# A/B of the exact fp32 TEV/output merger and fragment fast math against the previous int32
# implementation and Vulkan, through the "Run a game headless" tool. Opens a window while it runs.
#
#   METAL_GAME_ROM=<path> docs/metal-renderer/ab_exact.sh <output directory>
#
# MODE=bench (default) measures, MODE=shots saves the LCDs every 300 frames for comparison.
# SCALE (default 4), REPS (default 3) and CONFIGS (default "intmerge precise new vulkan").
# Config "glslang" is "new" with AZAHAR_MTL_EXP_GLSLANG=1 (shaders through glslang and
# SPIRV-Cross instead of the MSL written by the generators): its images must be identical.
set -eu
: "${METAL_GAME_ROM:?}"
build=$(cd "$(dirname "$0")/../../build" && pwd)
out=${1:?out dir}
mode=${MODE:-bench}
scale=${SCALE:-4}
reps=${REPS:-3}
mkdir -p "$out"; out=$(cd "$out" && pwd); cd "$build"
run() { # config name
    api=metal; im=0; pm=0; gl=0
    case $1 in
        intmerge) im=1; pm=1 ;; precise) pm=1 ;; new) ;; glslang) gl=1 ;; vulkan) api=vulkan ;;
    esac
    echo "== $2"
    rm -rf "$out/user_$2"; mkdir -p "$out/user_$2"
    if [ "$mode" = bench ]; then
        extra="METAL_GAME_BENCH=1 METAL_GAME_FRAMES=5400 METAL_GAME_WARMUP=300 METAL_GAME_LIMIT=0"
    else
        extra="METAL_GAME_FRAMES=5400 METAL_GAME_SHOT_EVERY=300"
    fi
    env DYLD_LIBRARY_PATH="$build/externals/MoltenVK/MoltenVK/dynamic/dylib/macOS" \
        AZAHAR_MTL_EXP_INT_MERGE=$im AZAHAR_MTL_EXP_PRECISE_MATH=$pm AZAHAR_MTL_EXP_GLSLANG=$gl \
        METAL_GAME_USER="$out/user_$2" METAL_GAME_OUT="$out/$2" METAL_GAME_API=$api \
        METAL_GAME_SCALE="$scale" METAL_GAME_PRESENT=800x960 METAL_GAME_WINDOW=1 $extra \
        perl -e 'alarm 900; exec @ARGV' ./bin/Release/tests "Run a game headless" |
        grep -E "^$api:" | tee "$out/$2.txt" || true
    rm -rf "$out/user_$2"
}
configs=${CONFIGS:-"intmerge precise new vulkan"}
if [ "$mode" = shots ]; then
    for c in $configs; do run $c "shots_$c"; done; exit 0
fi
for c in $configs; do run $c "warm_$c"; done
rep=1
while [ "$rep" -le "$reps" ]; do
    for c in $configs; do run $c "${c}_r${rep}"; done
    rep=$((rep + 1))
done
