"""Compare a CPU rollout with a GPU reference rollout of the same scene.

python tools/compare_rollouts.py <reference_dir> <candidate_dir>

Prints per-frame cloth position differences (mm) and the solver metrics of both runs side by side.
Exact equality is not expected (GPU uses an fp16 fused network and different float ordering);
what matters is that the difference stays small and the quality metrics agree.
"""

import json
import sys
from pathlib import Path

import numpy as np


def metrics(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines() if line.strip()]


def main(ref_dir: str, cand_dir: str) -> None:
    ref, cand = Path(ref_dir), Path(cand_dir)
    a, b = np.load(ref / "rollout.npz"), np.load(cand / "rollout.npz")
    pa, pb = a["positions"], b["positions"]
    n = min(len(pa), len(pb))
    if pa.shape[1:] != pb.shape[1:]:
        raise SystemExit(f"vertex count differs: {pa.shape} vs {pb.shape}")
    d = np.linalg.norm(pa[:n] - pb[:n], axis=-1) * 1000.0  # mm per vertex per frame
    print(f"frames compared: {n} (ref {len(pa)}, cand {len(pb)})")
    print("frame   time_s   mean_mm   p99_mm   max_mm")
    for i in sorted(set(np.linspace(0, n - 1, 12).astype(int))):
        print(f"{i:5d} {a['times'][i]:8.3f} {d[i].mean():9.3f} {np.percentile(d[i], 99):8.3f} {d[i].max():8.3f}")
    print(f"overall: mean {d.mean():.3f} mm, p99 {np.percentile(d, 99):.3f} mm, max {d.max():.3f} mm")

    ma, mb = metrics(ref), metrics(cand)
    keys = ["edge_p99", "edge_max", "bad_edge_fraction", "body_max_depth_mm", "vt_max_candidates", "ee_max_candidates"]
    print("\nstep   " + "  ".join(f"{k[:14]:>14s}(ref/cand)" for k in keys))
    by_step = {m["step"]: m for m in mb}
    for m in ma[:: max(1, len(ma) // 8)] + ma[-1:]:
        o = by_step.get(m["step"])
        if o is None:
            continue
        print(f"{m['step']:5d}  " + "  ".join(f"{m.get(k, float('nan')):11.3f}/{o.get(k, float('nan')):<11.3f}" for k in keys))
    ra, rb = json.loads((ref / "result.json").read_text()), json.loads((cand / "result.json").read_text())
    print(f"\nwall time: ref {ra['seconds']:.1f} s, cand {rb['seconds']:.1f} s, steps {ra['steps']}/{rb['steps']}, "
          f"cand {1000 * rb['seconds'] / max(rb['steps'], 1):.1f} ms/step, status {rb['status']}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
