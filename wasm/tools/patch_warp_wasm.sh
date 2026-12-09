#!/usr/bin/env bash
# wasm32 patches on top of the Warp 1.18.0 native headers (+ nedo-cpu atomics patch) in ./warp. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/../warp"
# 1. half <-> float: Clang has no _Float16 on wasm32; use the software path (fp16 is unused by NeDO kernels).
sed -i 's|^#elif defined(__clang__)$|#elif defined(__clang__) \&\& !defined(__wasm__)  // nedo-wasm: no _Float16 on wasm32|' builtin.h
grep -q "nedo-wasm: no _Float16" builtin.h
# 2. APIC (CUDA/CPU graph capture, unused here) static-asserts a 64-bit launch_bounds_t layout; skip on wasm32.
if ! grep -q "nedo-wasm: APIC layout" apic_internal.h; then
    sed -i 's|^static_assert(launch_bounds_layout_matches_apic_buffer<1>()|#if !defined(__wasm__)  // nedo-wasm: APIC layout asserts assume 64-bit size_t\n&|; s|^\(static_assert(launch_bounds_layout_matches_apic_buffer<4>().*\)$|\1\n#endif|' apic_internal.h
fi
grep -q "nedo-wasm: APIC layout" apic_internal.h
