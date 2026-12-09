#!/bin/sh
# Cold against warm macOS shader cache, through the "Run a game headless" tool, at 1x.
#
#   METAL_GAME_ROM=<path> docs/metal-renderer/cold_cache.sh [output directory]
#
# WARNING: before every cold run this deletes $(getconf DARWIN_USER_CACHE_DIR)com.apple.metal,
# the Metal shader cache that macOS shares between all unbundled programs of the user (app
# bundles have their own). macOS recreates it; those programs compile their shaders once more.
# REPS (default 2) overrides the number of cold/warm pairs per configuration.
set -eu
: "${METAL_GAME_ROM:?set METAL_GAME_ROM to the game to run}"
build=$(cd "$(dirname "$0")/../../build" && pwd)
out=${1:-$build/cold_cache}
reps=${REPS:-2}
cache="$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal"
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$build"

run() { # config name
    api=metal; nomc=0
    case $1 in metal_nomc) nomc=1 ;; vulkan) api=vulkan ;; esac
    echo "== $2"
    rm -rf "$out/user_$2"
    env DYLD_LIBRARY_PATH="$build/externals/MoltenVK/MoltenVK/dynamic/dylib/macOS" \
        AZAHAR_MTL_EXP_NO_MAX_CONCURRENT=$nomc \
        METAL_GAME_USER="$out/user_$2" METAL_GAME_OUT="$out/$2" METAL_GAME_API=$api \
        METAL_GAME_SCALE=1 METAL_GAME_PRESENT=800x960 METAL_GAME_WINDOW=1 METAL_GAME_BENCH=1 \
        METAL_GAME_FRAMES=5400 METAL_GAME_WARMUP=1 METAL_GAME_LIMIT=0 \
        perl -e 'alarm 900; exec @ARGV' ./bin/Release/tests "Run a game headless" |
        grep -E "^$api:" | tee "$out/$2.txt"
    rm -rf "$out/user_$2"
}

rep=1
while [ "$rep" -le "$reps" ]; do
    for c in metal metal_nomc vulkan; do
        rm -rf "$cache"
        run $c "${c}_cold_r${rep}"
        run $c "${c}_warm_r${rep}"
    done
    rep=$((rep + 1))
done
