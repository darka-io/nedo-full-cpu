#!/usr/bin/env bash
# Fills wasm/warp (Warp 1.18.0 native headers + bvh.cpp, mesh.cpp) and wasm/gen (Warp-generated CPU C++ of the NeDO
# kernels) from a CPU install of this repo. Prerequisites, from the repo root:
#   python tools/patch_warp_cpu_atomics.py
#   NEDO_DEVICE=cpu NEDO_CPU_THREADS=2 python wasm/tools/export.py --config examples/configs/rumba.yaml \
#       --weights checkpoints/2026-12-08.pt --out wasm/out --mode profile --steps 1 --warmup 0
#   (one rumba step compiles every kernel the runtime needs into Warp's kernel cache; any garment scene with a
#   multi-part body works)
# Usage: wasm/tools/collect_warp.sh [python]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${1:-python}
# importing nedo (threads >= 2) selects nedo's own kernel cache, whose modules carry the _cpu_forward_range entry
read -r native cache < <(cd .. && NEDO_DEVICE=cpu NEDO_CPU_THREADS=2 $PY -c "import os, nedo, warp as wp; wp.init(); print(os.path.join(os.path.dirname(wp.__file__), 'native'), wp.config.kernel_cache_dir)" | tail -1)
grep -rq "nedo-cpu patch: real CPU atomics" "$native" || { echo "Warp is not patched: run tools/patch_warp_cpu_atomics.py" >&2; exit 1; }
grep -lq "_cpu_forward_range" "$cache"/wp_*/*.cpp 2>/dev/null || { echo "no NeDO kernels with _cpu_forward_range in $cache: run the export.py step first" >&2; exit 1; }
rm -rf warp gen && mkdir -p warp gen
cp "$native"/*.h "$native"/bvh.cpp "$native"/mesh.cpp warp/
cp -r "$native"/nanovdb warp/
for d in "$cache"/wp_*/; do
    m=$(basename "$d")
    mkdir -p "gen/$m" && cp "$d"/*.cpp "gen/$m/"
done
echo "warp/: $(ls warp | wc -l) files, gen/: $(ls gen | wc -l) modules (from $cache)"
