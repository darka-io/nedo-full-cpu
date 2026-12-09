"""Self-check for nedo.cpu_parallel on the CPU machine: threaded launches give exact atomic results.

NEDO_DEVICE=cpu python tools/check_cpu_parallel.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NEDO_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

from nedo import cpu_parallel  # noqa: E402  (importing nedo enables it)

wp.config.quiet = True


@wp.kernel
def scatter(out: wp.array(dtype=wp.vec3), counts: wp.array(dtype=int)):
    i = wp.tid()
    wp.atomic_add(out, i % 7, wp.vec3(1.0, 2.0, 0.5))
    wp.atomic_add(counts, i % 5, 1)


@wp.kernel
def fmin(vals: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_min(out, i % 3, vals[i])


@wp.kernel
def heavy(out: wp.array(dtype=float), iters: int):
    i = wp.tid()
    acc = float(0.0)
    for k in range(iters):
        acc = acc + wp.sin(float(i + k)) * 0.5
    out[i] = acc


def main() -> int:
    n_threads = cpu_parallel.threads()
    print("threads", n_threads)
    ok = True
    n = 3_000_000
    out = wp.zeros(7, dtype=wp.vec3, device="cpu")
    counts = wp.zeros(5, dtype=int, device="cpu")
    wp.launch(scatter, dim=n, inputs=[out, counts], device="cpu")
    got = out.numpy().sum(0)
    want = np.array([n * 1.0, n * 2.0, n * 0.5])
    # float32 sums of 1.0/2.0/0.5 per bucket are exact up to 2^24 per bucket (n/7 < 2^24)
    ok &= np.allclose(got, want, rtol=0, atol=0) and counts.numpy().sum() == n
    print("scatter atomic_add exact:", got, counts.numpy().sum())

    rng = np.random.default_rng(0)
    vals = rng.normal(size=n).astype(np.float32)
    o = wp.array(np.full(3, 1e30, dtype=np.float32), device="cpu")
    wp.launch(fmin, dim=n, inputs=[wp.array(vals, device="cpu"), o], device="cpu")
    want_min = np.array([vals[k::3].min() for k in range(3)])
    ok &= np.array_equal(o.numpy(), want_min)
    print("float atomic_min exact:", np.array_equal(o.numpy(), want_min))

    h = wp.zeros(200_000, dtype=float, device="cpu")
    wp.launch(heavy, dim=200_000, inputs=[h, 10], device="cpu")
    t = time.perf_counter()
    wp.launch(heavy, dim=200_000, inputs=[h, 2000], device="cpu")
    dt = time.perf_counter() - t
    print(f"heavy kernel {dt * 1000:.0f} ms (serial was ~5000 ms on the office PC)")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
