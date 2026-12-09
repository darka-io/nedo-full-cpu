"""CPU twin of the Triton spatial-hash contact query in hash_kernels.py.

Same 64^3 wrapped grid, same cell size, same 18-range neighbour walk and candidate order, same
AABB pre-test, adjacency rejection, exact distance and filter, so the pair lists (including which
pairs survive a capped row) match the GPU. Rows write only their own slots, so a launch can be
split across threads (see ``parallel_launch``).
"""

import os
from concurrent.futures import ThreadPoolExecutor

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})

GRID = 64
THREADS = int(os.environ.get("NEDO_CPU_THREADS", os.cpu_count() or 1))
_pool = ThreadPoolExecutor(max_workers=THREADS) if THREADS > 1 else None


def parallel_launch(kernel, rows: int, inputs: list, *, min_chunk: int = 256):
    """Launch ``kernel`` over ``rows`` in contiguous chunks on a thread pool.

    The kernel's last input must be an int row offset. Warp releases the GIL while a CPU kernel
    runs, so chunks run in parallel. Only for kernels where each row writes its own outputs:
    Warp CPU atomics are not thread-safe.
    """
    if rows <= 0:
        return
    parts = max(1, min(THREADS, rows // min_chunk))
    if parts == 1 or _pool is None:
        wp.launch(kernel, dim=rows, inputs=[*inputs, 0], device="cpu")
        return
    step = (rows + parts - 1) // parts
    jobs = [
        _pool.submit(wp.launch, kernel, dim=min(step, rows - s), inputs=[*inputs, s], device="cpu")
        for s in range(0, rows, step)
    ]
    for job in jobs:
        job.result()


def build_grid(positions: torch.Tensor, primitives: torch.Tensor, radius: float, pair_margin: bool):
    """Torch version of grid_centers_extent + grid_keys_histogram + the argsort in hash._build_grid."""
    pts = positions[primitives.long()]  # (n, k, 3)
    low, high = pts.min(1).values, pts.max(1).values
    centers = (low + high) * 0.5
    extent = (high - low).amax() if len(primitives) else positions.new_zeros(())
    bound = extent if pair_margin else extent * 0.5
    cell = ((radius + bound) * 1.001 + 1.0e-6).reshape(1).to(torch.float32)
    k = torch.floor(centers / cell).to(torch.int32) & (GRID - 1)
    keys = (k[:, 0] + GRID * k[:, 1] + GRID * GRID * k[:, 2]).to(torch.int32)
    counts = torch.bincount(keys.long(), minlength=GRID**3)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(torch.int32)
    order = torch.argsort(keys, stable=True).int()
    return keys, cell, offsets, order


@wp.func
def _seg_dist(p: wp.vec3, q: wp.vec3, c: wp.vec3, d: wp.vec3, eps: float):
    u = q - p
    v = d - c
    r = p - c
    a = wp.dot(u, u)
    e = wp.dot(v, v)
    f = wp.dot(v, r)
    cc = wp.dot(u, r)
    b = wp.dot(u, v)
    denom = a * e - b * b
    s = float(0.0)
    if denom > 0.0:
        s = wp.clamp((b * f - cc * e) / denom, 0.0, 1.0)
    t = (b * s + f) / e
    if t < 0.0:
        s = wp.clamp(-cc / a, 0.0, 1.0)
    elif t > 1.0:
        s = wp.clamp((b - cc) / a, 0.0, 1.0)
    t = wp.clamp(t, 0.0, 1.0)
    if e <= eps:
        s = wp.clamp(-cc / a, 0.0, 1.0)
    if a <= eps:
        s = 0.0
        t = wp.clamp(f / e, 0.0, 1.0)
    if e <= eps:
        t = 0.0
    x = t * v - s * u - r
    return wp.length(x)


@wp.func
def _point_seg_sq(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    denom = wp.dot(d, d)
    t = float(0.0)
    if denom > 0.0:
        t = wp.clamp(wp.dot(p - a, d) / denom, 0.0, 1.0)
    x = p - (a + t * d)
    return wp.dot(x, x)


@wp.func
def _tri_dist(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    u = b - a
    v = c - a
    n = wp.cross(u, v)
    area = wp.dot(n, n)
    r = p - a
    best = float(1.0e30)
    inside = int(0)
    if area > 0.0:
        bv = wp.dot(wp.cross(r, v), n) / area
        bw = wp.dot(wp.cross(u, r), n) / area
        if bv >= 0.0 and bw >= 0.0 and 1.0 - bv - bw >= 0.0:
            x = p - (a + bv * u + bw * v)
            best = wp.dot(x, x)
            inside = 1
    if inside == 0:
        best = wp.min(best, _point_seg_sq(p, a, b))
        best = wp.min(best, _point_seg_sq(p, a, c))
        best = wp.min(best, _point_seg_sq(p, b, c))
    return wp.sqrt(best)


@wp.func
def _filtered(filters: wp.array(dtype=wp.int64), filter_offsets: wp.array(dtype=wp.int32),
              source: int, other: int, n: int):
    lo = filter_offsets[source]
    hi = filter_offsets[source + 1]
    key = wp.int64(source) * wp.int64(n) + wp.int64(other)
    while lo < hi:
        mid = (lo + hi) // 2
        if filters[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo < filter_offsets[source + 1] and filters[lo] == key


@wp.kernel
def query_rows(
    x: wp.array(dtype=wp.vec3), order: wp.array(dtype=wp.int32), keys: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32), prims: wp.array2d(dtype=wp.int32),
    filters: wp.array(dtype=wp.int64), filter_offsets: wp.array(dtype=wp.int32),
    targets: wp.array2d(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    cell: float, radius: float, eps: float, n: int, cap: int,
    vertex_triangle: int, use_filter: int, row_offset: int,
):
    row = wp.tid() + row_offset
    source = row
    min_row = int(0)
    a = int(0)
    b = int(0)
    p = wp.vec3()
    q = wp.vec3()
    cx = int(0)
    cy = int(0)
    cz = int(0)
    if vertex_triangle != 0:
        p = x[source]
        cx = int(wp.floor(p[0] / cell))
        cy = int(wp.floor(p[1] / cell))
        cz = int(wp.floor(p[2] / cell))
    else:
        source = order[row]
        key = keys[source]
        cx = key & 63
        cy = (key >> 6) & 63
        cz = (key >> 12) & 63
        a = prims[source, 0]
        b = prims[source, 1]
        p = x[a]
        q = x[b]
        min_row = row + 1  # undirected EE: each pair once
    r_aabb_sq = (radius + 1.0e-6) * (radius + 1.0e-6)
    count = int(0)
    start_x = (cx - 1) & 63
    for seg in range(18):
        y = (cy + (seg // 2) % 3 - 1) & 63
        z = (cz + seg // 6 - 1) & 63
        base = z * 4096 + y * 64
        lo = int(0)
        hi = int(0)
        if seg % 2 == 0:
            lo = start_x
            hi = wp.min(64, start_x + 3)
        else:
            lo = 0
            hi = wp.max(0, start_x + 3 - 64)
        first = wp.max(offsets[base + lo], min_row)
        last = offsets[base + hi]
        for other_row in range(first, last):
            other = order[other_row]
            c = prims[other, 0]
            d = prims[other, 1]
            u = x[c]
            v = x[d]
            hit = int(0)
            if vertex_triangle != 0:
                e = prims[other, 2]
                w = x[e]
                lo3 = wp.min(u, wp.min(v, w))
                hi3 = wp.max(u, wp.max(v, w))
                g = wp.max(wp.max(lo3 - p, p - hi3), wp.vec3(0.0))
                if wp.dot(g, g) < r_aabb_sq and source != c and source != d and source != e:
                    if _tri_dist(p, u, v, w) < radius:
                        hit = 1
            else:
                g = wp.max(wp.max(wp.min(p, q) - wp.max(u, v), wp.min(u, v) - wp.max(p, q)), wp.vec3(0.0))
                if wp.dot(g, g) < r_aabb_sq and a != c and a != d and b != c and b != d:
                    if _seg_dist(p, q, u, v, eps) < radius:
                        hit = 1
            if hit != 0 and use_filter != 0:
                if _filtered(filters, filter_offsets, source, other, n):
                    hit = 0
            if hit != 0:
                if count < cap:
                    targets[source, count] = other
                count += 1
    counts[source] = count


@wp.kernel
def query_cross_rows(
    x: wp.array(dtype=wp.vec3), src_edges: wp.array2d(dtype=wp.int32), order: wp.array(dtype=wp.int32),
    offsets: wp.array(dtype=wp.int32), prims: wp.array2d(dtype=wp.int32),
    targets: wp.array2d(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
    cell: float, radius: float, eps: float, cap: int, row_offset: int,
):
    source = wp.tid() + row_offset
    a = src_edges[source, 0]
    b = src_edges[source, 1]
    p = x[a]
    q = x[b]
    mid = (p + q) * 0.5
    cx = int(wp.floor(mid[0] / cell))
    cy = int(wp.floor(mid[1] / cell))
    cz = int(wp.floor(mid[2] / cell))
    r_aabb_sq = (radius + 1.0e-6) * (radius + 1.0e-6)
    count = int(0)
    start_x = (cx - 1) & 63
    for seg in range(18):
        y = (cy + (seg // 2) % 3 - 1) & 63
        z = (cz + seg // 6 - 1) & 63
        base = z * 4096 + y * 64
        lo = int(0)
        hi = int(0)
        if seg % 2 == 0:
            lo = start_x
            hi = wp.min(64, start_x + 3)
        else:
            lo = 0
            hi = wp.max(0, start_x + 3 - 64)
        for other_row in range(offsets[base + lo], offsets[base + hi]):
            other = order[other_row]
            c = prims[other, 0]
            d = prims[other, 1]
            u = x[c]
            v = x[d]
            g = wp.max(wp.max(wp.min(p, q) - wp.max(u, v), wp.min(u, v) - wp.max(p, q)), wp.vec3(0.0))
            if wp.dot(g, g) < r_aabb_sq and a != c and a != d and b != c and b != d:
                if _seg_dist(p, q, u, v, eps) < radius:
                    if count < cap:
                        targets[source, count] = other
                    count += 1
    counts[source] = count


def _wp(t, dtype=None):
    return wp.from_torch(t.contiguous(), dtype=dtype, requires_grad=False)


def query(positions, prims, keys, cell, offsets, order, filters, filter_offsets,
          targets, counts, radius, epsilon, is_vt):
    """Fill ``targets``/``counts`` exactly like hash_kernels.query_contacts."""
    rows = len(counts)
    use_filter = filter_offsets is not None
    empty64 = torch.empty(0, dtype=torch.int64)
    empty32 = torch.zeros(1, dtype=torch.int32)
    parallel_launch(query_rows, rows, [
        _wp(positions, wp.vec3), _wp(order), _wp(keys), _wp(offsets), _wp(prims.int()),
        _wp(filters if use_filter else empty64), _wp(filter_offsets if use_filter else empty32),
        _wp(targets), _wp(counts), float(cell), float(radius), float(epsilon), len(prims),
        targets.shape[1], int(is_vt), int(use_filter),
    ])


def query_cross(positions, src_edges, prims, cell, offsets, order, targets, counts, radius, epsilon):
    parallel_launch(query_cross_rows, len(counts), [
        _wp(positions, wp.vec3), _wp(src_edges.int()), _wp(order), _wp(offsets), _wp(prims.int()),
        _wp(targets), _wp(counts), float(cell), float(radius), float(epsilon), targets.shape[1],
    ])


def pack(kept, targets, offsets, canonicalize):
    """Torch version of hash_kernels.pack: flatten the first ``kept[row]`` targets of every row."""
    rows, cap = targets.shape
    slot = torch.arange(cap, dtype=torch.int32)
    mask = slot[None, :] < kept[:, None]
    src = torch.arange(rows, dtype=torch.int32)[:, None].expand(rows, cap)[mask]
    dst = targets[mask]
    if canonicalize:
        src, dst = torch.minimum(src, dst), torch.maximum(src, dst)
    return src.contiguous(), dst.contiguous()
