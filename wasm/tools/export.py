"""Browser inputs for the NeDO WebAssembly runtime, plus the reference data used to check it (run from the repo root,
on the CPU install: NEDO_DEVICE=cpu).

  weights: NDW1 weights file (dist/nedo-weights-<checkpoint>.bin): "NDW1" | uint32 header length | JSON header
           {"tensors": [{"name", "shape", "offset"}]} | float32 tensors
  pack:    scene pack <scene>.nsp (or <scene>-<N>.nsp with --pack-steps N): uncompressed .npz with the solver state
           after the model build (vertex order permuted for locality), inv_perm and the original faces for output
  export:  scene.npz with the weights inside, for the C++ parity harness
  trace:   phase-level inputs/outputs of steps 1..N, for parity checks (NEDO_CPU_THREADS=1 for a fixed atomic order)
  profile: ms/step per Warp kernel and per phase (also compiles every kernel into Warp's cache, see collect_warp.sh)

NEDO_DEVICE=cpu python wasm/tools/export.py --config examples/configs/rumba.yaml \
    --weights checkpoints/2026-12-08.pt --out wasm/out --mode weights,pack --pack-steps 300
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import nedo  # noqa: E402,F401  (enables cpu_parallel)
from infer import load_plan_and_scene, reorder_scene, with_scene_constraints  # noqa: E402
from nedo.config import inference_weights, load_checkpoint  # noqa: E402
from nedo.energy.physical import _stretching_coefficients  # noqa: E402
from nedo.model import ModelBuilder  # noqa: E402
from nedo.nn.network import LearnedOptimizer  # noqa: E402
from nedo.solver.solver import Solver, _INIT_MODES  # noqa: E402
from nedo.state import Control, State  # noqa: E402


def a(t):
    if t is None:
        return np.zeros(0, np.float32)
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu()
        if t.dtype == torch.bool:
            t = t.to(torch.uint8)
        return np.ascontiguousarray(t.numpy())
    return np.ascontiguousarray(np.asarray(t))


def build(config_path, weights_path):
    device = torch.device("cpu")
    plan, config, scene = load_plan_and_scene(config_path.resolve(), device)
    weights = inference_weights(load_checkpoint(weights_path.resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).eval()
    network.load_state_dict(weights["network"])
    orig_faces = scene.faces.clone()
    _, inv_perm = reorder_scene(scene)
    scene.web = dict(orig_faces=orig_faces.int(), inv_perm=inv_perm.int(), save_stride=int(plan["save_stride"]),
                     name=config_path.stem)
    if scene.tets is not None or plan.get("body_motion") or plan.get("exclude_hand_contact"):
        raise SystemExit("spike exporter handles cloth scenes with a recorded body only")
    model = ModelBuilder(scene.rest, scene.faces, pinned=scene.pin_mask,
                         stitches=(scene.stitch_indices, scene.stitch_ratios),
                         ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)
    solver = Solver(model, network, scene.body_faces, config=config.solver, prescribe_pins=scene.prescribe_before_step)
    solver.energy = with_scene_constraints(solver.energy, scene, plan)
    if solver.has_pins or getattr(solver.energy, "attachment_ids", torch.empty(0)).numel():
        raise SystemExit("spike exporter: pins/attachments not supported")
    return plan, config, scene, model, network, solver


def export(out, plan, config, scene, model, network, solver, pack_steps=None):
    """scene.npz for the test harness (with net.* weights); with pack_steps: a browser scene pack (no weights,
    plus inv_perm/orig_faces/save_stride; pack_steps > 0 keeps only the body frames that many steps need)."""
    from nedo.collision.hash import _filter_offsets
    m, mat, phys, sc = model, model.material, model.config, config.solver
    faces = m.faces.int()
    edges = m.edges.int()
    vt_off = _filter_offsets("vt", m.vertex_triangle_filter, faces, len(m.rest))
    ee_off = _filter_offsets("ee", m.edge_edge_filter, edges, len(edges))
    bulk, slope = _stretching_coefficients(mat)
    dt = phys.dt
    steps = plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)))
    energy = solver.energy
    stitched = hasattr(energy, "indices")
    scalars = dict(
        dt=dt, gravity=phys.gravity, damping_rate=phys.damping_rate,
        body_radius=phys.body_contact_radius, body_k=phys.body_contact_stiffness,
        cloth_radius=phys.cloth_contact_radius, cloth_k=phys.cloth_contact_stiffness,
        friction=mat.friction, cloth_friction=mat.friction if mat.cloth_friction is None else mat.cloth_friction,
        friction_eps=phys.friction_eps, tri_ke=mat.tri_ke, bulk=bulk, slope=slope,
        edge_eps=sc.edge_eps, query_radius=sc.query_radius, dat_gamma=sc.dat_gamma,
        iterations=sc.iterations, init_mode=_INIT_MODES[sc.initialization], dat=int(sc.dat),
        reuse_contacts=int(sc.reuse_contacts), max_log_scale=solver.max_log_scale,
        initial_scale=network.initial_scale, width=network.width, depth=network.depth,
        stitch_stiffness=energy.stiffness if stitched else 0.0, steps=steps,
        body_components=len(solver.body_query.components),
    )
    if not sc.dat or not sc.reuse_contacts or phys.cloth_contact_stiffness == 0.0:
        raise SystemExit("spike driver assumes dat=true, reuse_contacts=true, cloth contact on")
    arrays = dict(
        positions=scene.positions, velocity=scene.velocity, faces=faces, edges=edges,
        vertex_mass=m.vertex_mass, dm_inverse=m.dm_inverse, face_area=m.face_area,
        bending_indices=m.bending_indices.int(), bending_weight=m.bending_weight, pinned=m.pinned,
        vt_filter=m.vertex_triangle_filter, ee_filter=m.edge_edge_filter,
        vt_filter_offsets=vt_off, ee_filter_offsets=ee_off,
        graph_neighbors=solver.graph.neighbors.int(), graph_row_ptr=solver.graph.row_ptr.int(),
        stitch_indices=energy.indices if stitched else torch.zeros((0, 3), dtype=torch.int64),
        stitch_ratios=energy.ratios if stitched else torch.zeros(0),
        body_faces=solver.body_query.faces, body_frames=scene.bodies, body_times=np.asarray(scene.times, np.float64),
        scalars_json=np.frombuffer(json.dumps(scalars).encode(), np.uint8),
    )
    for i, part in enumerate(solver.body_query.components):
        arrays[f"body_component_{i}"] = part.int()
    if pack_steps is None:
        for name, value in network.state_dict().items():
            arrays[f"net.{name}"] = value.float()
        path = out / "scene.npz"
    else:
        web = scene.web
        arrays.update(orig_faces=web["orig_faces"], inv_perm=web["inv_perm"], save_stride=np.int32([web["save_stride"]]))
        name = web["name"]
        if pack_steps > 0:
            times = np.asarray(scene.times, np.float64)
            t_end = times[0] + pack_steps * dt
            keep = min(len(times), int(np.searchsorted(times, t_end, side="right")) + 1)
            arrays["body_frames"], arrays["body_times"] = scene.bodies[:keep], times[:keep]
            scalars["steps"] = min(steps, pack_steps)
            arrays["scalars_json"] = np.frombuffer(json.dumps(scalars).encode(), np.uint8)
            name = f"{name}-{pack_steps}"
        path = out / f"{name}.nsp"
    with open(path, "wb") as f:  # a file object: np.savez would append ".npz" to a path
        np.savez(f, **{k: a(v) for k, v in arrays.items()})
    print("export", path, path.stat().st_size, json.dumps(scalars))


def export_weights(out, weights_path):
    """NDW1: "NDW1" | uint32 LE header length | JSON header (space-padded to 8) | float32 tensors, 8-aligned."""
    ckpt = inference_weights(load_checkpoint(weights_path.resolve()))
    tensors, blobs, offset = [], [], 0
    for name, value in ckpt["network"].items():
        data = value.float().contiguous().numpy().tobytes()
        tensors.append({"name": name, "shape": list(value.shape), "offset": offset})
        blobs.append(data + b"\0" * (-len(data) % 8))
        offset += len(blobs[-1])
    header = {"format": "nedo-weights", "version": 1, "source": weights_path.name,
              "network": ckpt["config"]["network"], "tensors": tensors}
    h = json.dumps(header).encode()
    h += b" " * (-(8 + len(h)) % 8)
    path = out / f"nedo-weights-{weights_path.stem}.bin"
    path.write_bytes(b"NDW1" + len(h).to_bytes(4, "little") + h + b"".join(blobs))
    print("weights", path, path.stat().st_size)


def controls_for(scene, dt, frames):
    previous = scene.body_at(0)
    for frame in range(1, frames + 1):
        body = scene.body_at(frame * dt)
        yield Control(previous, body)
        previous = body


DETAIL_STEPS = 3


def trace(out, plan, config, scene, model, network, solver, steps):
    events = {}
    counter = [0]
    detail = [True]  # phase events for the first DETAIL_STEPS steps, then step-end states only

    def rec(kind, **arrays):
        if not detail[0] and kind != "state":
            return
        i = counter[0]
        counter[0] += 1
        for k, v in arrays.items():
            events[f"{i:04d}_{kind}.{k}"] = a(v)

    bq = solver.body_query
    q0 = bq.query

    def query(candidate, body_next, body_current=None, **kw):
        res = q0(candidate, body_next, body_current, **kw)
        rec("body", candidate=candidate, body_next=body_next, body_current=body_current,
            points=res.collision_points, disp=res.collision_displacement, normals=res.collision_normals)
        return res
    bq.query = query

    p0 = solver.predict

    def predict(state, control, **kw):
        prev = state.velocity if state.previous_velocity is None else state.previous_velocity
        inputs = (state.positions.clone(), state.velocity.clone(), prev.clone())
        inertial, target = p0(state, control, **kw)
        rec("predict", positions=inputs[0], velocity=inputs[1], prev_vel=inputs[2], inertial=inertial, target=target)
        return inertial, target
    solver.predict = predict

    d0 = solver.detect

    def detect(reference):
        snap = d0(reference)
        c = snap.contacts
        rec("detect", reference=snap.reference, vt_v=c.vertex_ids, vt_f=c.face_ids, ee_a=c.edge_a, ee_b=c.edge_b)
        return snap
    solver.detect = detect

    j0 = solver.dat.project

    def project(snapshot, proposed, current, **kw):
        res = j0(snapshot, proposed, current, **kw)
        rec("project", proposed=proposed, current=current, positions=res.positions, refresh=res.needs_refresh,
            vt_n=np.int32([snapshot.contacts.vertex_ids.numel()]))
        return res
    solver.dat.project = project

    g0 = solver.energy.gradient

    def gradient(candidate, inertial, current, body_contact=None, **kw):
        g = g0(candidate, inertial, current, body_contact, **kw)
        rec("gradient", candidate=candidate, inertial=inertial, current=current, gradient=g)
        return g
    solver.energy.gradient = gradient

    n0 = solver.network_update

    def network_update(inputs):
        h = inputs["history"]
        update, hist = n0(inputs)
        rec("network", gradient=inputs["gradient"][0], last_gradient=h.last_gradient[0], last_update=h.last_update[0],
            log_scale=h.log_scale.reshape(3), update=update[0], out_log_scale=hist.log_scale.reshape(3))
        return update, hist
    solver.network_update = network_update

    state = State(scene.positions.clone(), scene.velocity.clone())
    for control in controls_for(scene, config.physics.dt, steps):
        solver.step(state, control, compute_energy=False)
        detail[0] = state.frame < DETAIL_STEPS
        if state.frame <= DETAIL_STEPS or state.frame % 10 == 0 or state.frame == steps:
            rec("state", positions=state.positions, velocity=state.velocity, frame=np.int32([state.frame]))
    np.savez(out / "trace.npz", **events)
    print("trace events", counter[0], "arrays", len(events))


def profile(out, plan, config, scene, model, network, solver, steps, warmup):
    from warp._src import context
    kernel_t = defaultdict(float)
    kernel_n = defaultdict(int)
    inv0 = context.invoke

    def invoke(kernel, hooks, params, adjoint):
        t = time.perf_counter()
        r = inv0(kernel, hooks, params, adjoint)
        kernel_t[kernel.key] += time.perf_counter() - t
        kernel_n[kernel.key] += 1
        return r
    context.invoke = invoke

    phase_t = defaultdict(float)

    def timed(obj, name, label):
        f = getattr(obj, name)

        def w(*args, **kw):
            t = time.perf_counter()
            r = f(*args, **kw)
            phase_t[label] += time.perf_counter() - t
            return r
        setattr(obj, name, w)
    timed(solver.body_query, "query", "body_query")
    timed(solver, "predict", "predict")
    timed(solver, "detect", "detect")
    timed(solver.dat, "project", "dat_project")
    timed(solver.energy, "gradient", "gradient")
    timed(solver, "network_update", "network")

    state = State(scene.positions.clone(), scene.velocity.clone())
    started = None
    for frame, control in enumerate(controls_for(scene, config.physics.dt, warmup + steps)):
        if frame == warmup:
            kernel_t.clear(), kernel_n.clear(), phase_t.clear()
            started = time.perf_counter()
        solver.step(state, control, compute_energy=False)
    total = time.perf_counter() - started
    from nedo import cpu_parallel
    res = dict(
        threads=cpu_parallel.threads(), torch_threads=torch.get_num_threads(), steps=steps,
        ms_per_step=1000 * total / steps,
        phases_ms_per_step={k: 1000 * v / steps for k, v in sorted(phase_t.items(), key=lambda x: -x[1])},
        kernels_ms_per_step={k: round(1000 * v / steps, 3) for k, v in sorted(kernel_t.items(), key=lambda x: -x[1])},
        kernel_launches_per_step={k: kernel_n[k] / steps for k in kernel_n},
        net_mode=os.environ.get("NEDO_CPU_NET", "compile"),
    )
    name = f"profile-t{res['threads']}.json"
    (out / name).write_text(json.dumps(res, indent=1))
    print(name, json.dumps(res)[:400])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", default="export,trace")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--pack-steps", type=int, default=0, help="pack mode: keep body frames for this many steps (0 = all)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("NEDO_CPU_THREADS", "1"))
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    for mode in args.mode.split(","):
        if mode == "weights":
            export_weights(args.out, args.weights)
            continue
        built = build(args.config, args.weights)  # fresh solver per mode: no state carried over
        if mode == "export":
            export(args.out, *built)
        elif mode == "pack":
            export(args.out, *built, pack_steps=args.pack_steps)
        elif mode == "trace":
            trace(args.out, *built, args.steps)
        elif mode == "profile":
            profile(args.out, *built, args.steps, args.warmup)


if __name__ == "__main__":
    main()
