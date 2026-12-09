#!/usr/bin/env bash
# Builds the NeDO WebAssembly runtime into dist/. Needs Emscripten (tested with emsdk 7.0.4: em++ on PATH) and
# warp/ + gen/ from tools/collect_warp.sh.
#   ./build.sh          -> dist/nedo-core.{js,wasm}     SIMD + pthreads (cross-origin isolated pages)
#                          dist/nedo-core-st.{js,wasm}  SIMD, one thread (any page)
set -euo pipefail
cd "$(dirname "$0")"
[ -d warp ] && [ -d gen ] || { echo "run tools/collect_warp.sh first" >&2; exit 1; }
tools/patch_warp_wasm.sh
python3 tools/gen_kernels_h.py gen src/kernels_gen.h >/dev/null
# the inference-path kernels live in these modules
MODULES=$(ls gen/*/*.cpp | grep -v -e __main__ -e cross_contact -e train.batch -e energy.kernels)
# -ffp-contract=off: no FMA contraction, which reproduces Warp's CPU JIT results bit for bit (measured)
COMMON="-O3 -ffp-contract=off -std=c++17 -msimd128 -Iwarp -Isrc -fno-exceptions -Wno-everything"
EXPORTS=_malloc,_free,_nedo_load_weights,_nedo_load_scene,_nedo_reset,_nedo_step,_nedo_info,_nedo_dt,_nedo_cloth,_nedo_cloth0,_nedo_body,_nedo_cloth_faces,_nedo_body_faces,_nedo_error,_nedo_timers,_nedo_import_obj,_nedo_report

build() {  # name pthread-flags extra-link
    local out=build/$1 objs=() pids=()
    mkdir -p "$out"
    for m in $MODULES; do
        local n; n=$(basename "$m" .cpp)
        sed '/#define WP_NO_CRT/d' "$m" > "$out/$n.cpp"  # WP_NO_CRT is for Warp's own libc-less JIT
        em++ $COMMON $2 -c "$out/$n.cpp" -o "$out/$n.o" & pids+=($!); objs+=("$out/$n.o")
    done
    for f in warp/bvh.cpp warp/mesh.cpp src/warp_stubs.cpp; do
        em++ $COMMON $2 -fexceptions -DWP_DISABLE_CUBQL -c "$f" -o "$out/$(basename "$f" .cpp).o" & pids+=($!)
        objs+=("$out/$(basename "$f" .cpp).o")
    done
    for f in src/nedo.cpp src/network.cpp src/api.cpp src/import.cpp; do
        em++ $COMMON $2 -fexceptions -c "$f" -o "$out/$(basename "$f" .cpp).o" & pids+=($!)
        objs+=("$out/$(basename "$f" .cpp).o")
    done
    for p in "${pids[@]}"; do wait "$p"; done
    # fixed 512 MB memory (rumba peaks at ~180 MB): no growth, so JS views of the heap never go stale
    em++ $COMMON $2 -fexceptions "${objs[@]}" $3 -sMODULARIZE -sEXPORT_ES6 -sEXPORT_NAME=createNedoCore \
        -sENVIRONMENT=web,worker -sINITIAL_MEMORY=512MB -sSTACK_SIZE=4MB -sEXPORTED_FUNCTIONS=$EXPORTS \
        -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,HEAPF64,HEAP32,UTF8ToString -o "dist/$1.js"
}
build nedo-core "-pthread" "-sPTHREAD_POOL_SIZE=8"
build nedo-core-st "" ""
ls -la dist/nedo-core*
