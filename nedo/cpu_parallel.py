"""Run Warp CPU kernels on several threads.

Warp 1.18 runs a CPU launch as one serial loop over all rows. This module:
1. adds a ``<kernel>_cpu_forward_range(dim, args, begin, end)`` entry point to Warp's CPU code template,
2. looks that symbol up next to the normal ``_cpu_forward`` hook, and
3. wraps Warp's CPU ``invoke`` so a large launch is split into row ranges on a thread pool
   (ctypes releases the GIL during the call).

Process-wide: every CPU launch is split, NeDO's or not. NeDO kernels use no tiles; ``wp::shared_tile_storage`` is a
per-module global, so tile kernels from other code would race. Multi-dim launches are fine: each range calls the
same ``_cpu_kernel_forward(dim, task_index)`` the serial loop uses.
Correct only with real CPU atomics; ``enable`` refuses unless tools/patch_warp_cpu_atomics.py has been
applied to the installed Warp. Kernels correct on the GPU (concurrent rows) are then correct here.
Uses its own kernel cache directory so modules compiled without the range entry are never reused.
"""

import ctypes
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

ATOMICS_MARKER = "nedo-cpu patch: real CPU atomics"
MIN_ROWS_PER_THREAD = int(os.environ.get("NEDO_CPU_MIN_ROWS", 2048))

_RANGE_TEMPLATE = """

extern "C" {{

WP_API void {name}_cpu_forward_range(
    wp::launch_bounds_t<{launch_ndim}> *dim,
    wp_args_{name} *_wp_args,
    size_t begin,
    size_t end)
{{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    for (size_t task_index = begin; task_index < end; ++task_index)
    {{
        {name}_cpu_kernel_forward(*dim, task_index, _wp_args);
    }}
}}

}} // extern C

"""

_RANGE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
_state = {"threads": 1, "pool": None}


def threads() -> int:
    return _state["threads"]


def enable(n_threads: int | None = None) -> int:
    """Patch Warp for threaded CPU launches. Returns the thread count in use (1 = disabled)."""
    import warp as wp
    from warp._src import codegen, context

    if _state["pool"] is not None:
        return _state["threads"]
    # more than ~16 threads loses to dispatch overhead (1.4x slower at 56 than 16 on a Xeon E5-2683 v3, 2026-12-09)
    n = int(n_threads or os.environ.get("NEDO_CPU_THREADS") or min(os.cpu_count() or 1, 16))
    header = Path(wp.__file__).parent / "native" / "builtin.h"
    if n <= 1 or ATOMICS_MARKER not in header.read_text():
        if n > 1:
            print("[nedo] Warp CPU atomics are not patched; CPU kernels stay single-threaded "
                  "(run tools/patch_warp_cpu_atomics.py)", flush=True)
        return 1

    if wp.config.kernel_cache_dir is None:
        # The header is not part of Warp's module hash: key the cache on it so a re-patched header recompiles.
        tag = hashlib.sha1(header.read_bytes()).hexdigest()[:10]
        wp.config.kernel_cache_dir = str(Path.home() / ".cache" / f"warp-nedo-cpu-{wp.__version__}-{tag}")
    if "_cpu_forward_range" not in codegen.cpu_module_template_forward:
        codegen.cpu_module_template_forward += _RANGE_TEMPLATE

    original_hooks = context.ModuleExec.get_kernel_hooks

    def get_kernel_hooks(self, kernel):
        hooks = original_hooks(self, kernel)
        if self.device.is_cpu and not hasattr(hooks, "forward_range"):
            name = self.get_kernel_mangled_name(kernel)
            addr = context.runtime.llvm.wp_lookup(self.handle.encode("utf-8"), (name + "_cpu_forward_range").encode("utf-8"))
            hooks.forward_range = _RANGE_FN(addr) if addr else None
            if not addr:
                print(f"[nedo] {kernel.key}: no threaded CPU entry (stale cache?), running serial", flush=True)
        return hooks

    original_invoke = context.invoke
    pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="nedo-cpu")

    def invoke(kernel, hooks, params, adjoint):
        run = getattr(hooks, "forward_range", None)
        size = params[0].size
        parts = min(n, size // MIN_ROWS_PER_THREAD)
        if adjoint or run is None or parts < 2:
            return original_invoke(kernel, hooks, params, adjoint)
        args, _ = context._build_cpu_args_structs(kernel, hooks, params, False)
        bounds, packed = ctypes.byref(params[0]), ctypes.byref(args)
        step = (size + parts - 1) // parts
        jobs = []
        try:
            for s in range(0, size, step):
                jobs.append(pool.submit(run, bounds, packed, s, min(s + step, size)))
            for job in jobs:
                job.result()
        finally:  # never free ``args`` while a worker may still use it (e.g. on Ctrl-C)
            wait(jobs)

    context.ModuleExec.get_kernel_hooks = get_kernel_hooks
    context.invoke = invoke
    _state.update(threads=n, pool=pool)
    return n
