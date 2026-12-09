# nedo-full-cpu: the full NeDO model, 1:1 on CPU (research use only)

**No GPU needed.** The original NeDO cloth simulator, unchanged, on an ordinary CPU. Have a GPU? [TinyNeDO](https://github.com/wrong-nebula/tinyNeDO) runs a smaller retrained NeDO in real time on WebGPU.

**Try it in your browser: [darka.io/nedo](https://darka.io/nedo/).** Watch finished runs, or simulate one on your own CPU with the WebAssembly build in `wasm/`.

This is an unofficial port of [NeDO](https://github.com/zhojyu/nedo) (upstream commit `5f9e94f`) that runs the
**unchanged** upstream models and solver on a CPU with no GPU. The network weights, energies and solver steps are
the same as upstream. Only the device-specific parts were replaced. It is not affiliated with or endorsed by the NeDO
authors. Everything below the "Upstream README" line is the original README. The upstream instructions for CUDA
still apply.

**Weights on Hugging Face** ([darkaIO/nedo-full-cpu](https://huggingface.co/darkaIO/nedo-full-cpu); this GitHub repo holds the code only). `checkpoints/2026-12-05.pt` and `checkpoints/2026-12-08.pt` are the upstream NeDO checkpoints
(zhojyu/nedo@5f9e94f), redistributed unchanged. The code is Apache-2.0; the weights are not: they are for non-commercial research use only. **The NeDO authors state that these
weights, and the upstream example data, "should be treated as non-commercial / research-only"**
([zhojyu/nedo#3](https://github.com/zhojyu/nedo/issues/3)): the training motions come from
[VTO-Dataset](https://github.com/isantesteban/vto-dataset), which uses AMASS (non-commercial research), and the example
bodies are converted from [SMPL](https://smpl.is.tue.mpg.de). This repository grants no rights beyond upstream's.

## What changed (Apache-2.0 §4)

- `nedo/collision/hash_cpu.py` (new): a Warp CPU twin of the Triton broad phase. `hash.py`, `collision/__init__.py`:
  dispatch by device.
- `nedo/cpu_parallel.py` (new): splits Warp CPU kernel launches across threads. Warp 1.18 runs CPU kernels serially.
- `tools/patch_warp_cpu_atomics.py` (new): makes Warp's CPU atomics real atomics. It is required for threaded
  launches and supports Warp 1.18.0 only.
- `nedo/solver/solver.py`: CUDA-graph guard; CPU network modes (`torch.compile` by default, which is exact; bf16 is
  opt-in).
- `nedo/config.py`, `nedo/__init__.py`, `infer.py`, `nedo/energy/physical.py`, `nedo/nn/__init__.py`,
  `nedo/warp_utils.py`: device guards (a CPU fallback instead of "requires a CUDA GPU", no pinned memory or CUDA sync
  on CPU, an SM-count fix).
- `wasm/` (new): the WebAssembly runtime for browsers (C++ driver and network, JS API, prebuilt builds), and `NOTICE`.
- `tools/check_cpu_parallel.py`, `tools/compare_rollouts.py` (new): a threading self-check and a rollout comparison
  against GPU output.

## CPU quick start

Tested on Linux x86-64 with Python 3.12, `torch==2.14.1+cpu`, `warp-lang==1.18.0` and numpy 2. No GPU needed.

```bash
git clone https://github.com/darka-io/nedo-full-cpu && cd nedo-full-cpu
python -m venv .venv && . .venv/bin/activate
python -m pip install -U huggingface_hub
hf download darkaIO/nedo-full-cpu checkpoints/2026-12-08.pt --local-dir .   # weights live on Hugging Face (research use only)
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install warp-lang==1.18.0 pyvista imageio-ffmpeg -e .
python tools/patch_warp_cpu_atomics.py   # once per Warp install: real CPU atomics for threaded kernels

# First run: needs no extra downloads (the scene is generated in code)
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-08.pt --output outputs/sphere
python render.py outputs/sphere
```

`sphere`, `beam-mass-ratio` and `beam-stiffness-ratio` need nothing else. The garment scenes (rumba, two-layers,
basketball, ...) need the upstream example assets: download
[nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0)
and unpack it **next to** this folder (`../nedo-examples/`), then:

```bash
python infer.py --config examples/configs/rumba.yaml --weights checkpoints/2026-12-08.pt --output outputs/rumba
python render.py outputs/rumba
```

`NEDO_DEVICE=cpu python tools/check_cpu_parallel.py` checks that threaded CPU launches are patched correctly.

On a machine with no CUDA, the CPU path is chosen automatically. `NEDO_DEVICE=cpu` forces it on a GPU machine.
Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `NEDO_DEVICE` | auto | `cpu` forces the CPU path |
| `NEDO_CPU_THREADS` | `min(cores, 16)` | threads for Warp CPU launches |
| `NEDO_CPU_MIN_ROWS` | `2048` | minimum rows per thread before a launch is split |
| `NEDO_CPU_NET` | `compile` | `compile` (exact, fastest exact mode), `fp32` (eager), `bf16` (faster, about 2x more drift) |

## Results (measured 2026-12-09, stock checkpoint `2026-12-08.pt`)

| Hardware | rumba (1452 steps) | two-layers (4040 steps) |
|---|---|---|
| RTX 4090 (upstream CUDA path, reference) | 3.5 ms/step (5.0 s) | 2.6 ms/step (10.45 s) |
| Ryzen 7 7840HS, 8C/16T, idle | 158 ms/step | ~330 ms/step |
| Ryzen 7 7840HS under other load | 205–228 ms/step (bf16: 153) | |
| Xeon E5-2683 v3 (WSL) | ~875 ms/step serial, ~940 threaded | |

On older server CPUs, threading barely helps. Use `NEDO_CPU_THREADS=1` there.

**Accuracy against the GPU run:** the edge-stretch p99 is 1.14 on both, with zero body penetrations and zero bad
edges on both. The per-vertex drift from the GPU is 7 mm mean and 41 mm p99. Two CPU runs differ from each other by a
similar amount (5.4 mm / 32 mm), so the drift comes from chaotic cloth dynamics, not from the port.
`tools/compare_rollouts.py` reproduces the comparison.

## Run in the browser (WebAssembly)

[`wasm/`](wasm/README.md) has the same solver and network compiled to WebAssembly: no GPU, no server, SIMD and up to 8
threads (one thread on pages without cross-origin isolation). It matches this CPU port within summation-order drift.
Rumba runs at ~350 ms/step in Chromium with 8 threads. It ships prebuilt in `wasm/dist/` with a small JS API
(`createRuntime` → `download` → `probe` → `run`). Use it as the no-WebGPU fallback for a browser NeDO project. See
[wasm/README.md](wasm/README.md).

## Citation and credits

Please cite the NeDO paper (BibTeX below) and [NVIDIA Warp](https://github.com/NVIDIA/warp). Code licence:
Apache-2.0, the same as upstream ([LICENSE](LICENSE)).

---

# Upstream README

# Neural Deformable Optimizer

Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen†

\* Equal contribution † Corresponding authors

[Project Page](https://zhoujingyu.com/nedo/) | [Paper](https://zhoujingyu.com/nedo.pdf) | [X (Twitter)](https://x.com/AnkaHeChen/status/2129458926328639587) | [Video (YouTube)](https://www.youtube.com/watch?v=L8yE6wU7ZVw) | [Video (BiliBili)](https://www.bilibili.com/video/BV1CiCwzBE62)

![teaser of neural deformable optimizer](./assets/teaser.jpg)

This repository provides a standalone implementation of Neural Deformable Optimizer (NeDO).

We are also actively integrating NeDO into [Newton](https://github.com/newton-physics/newton-neural) as `SolverNeDO`, expanding the "D" from *Deformable* to *Dynamics* with experimental support for rigid bodies, articulations, and more. See [PR #8](https://github.com/newton-physics/newton-neural/pull/8).

- **2026-12-08** We released the training code.
- **2026-12-06** We released the simplified implementation and [posted about it on X (Twitter)](https://x.com/AnkaHeChen/status/2129458926328639587).
- **2026-12-04** We released the [paper](https://zhoujingyu.com/nedo.pdf) and [video](https://www.youtube.com/watch?v=L8yE6wU7ZVw).

## Installation

Tested Environment: Linux with an NVIDIA GPU (CUDA 12).

```bash
conda env create -f environment.yml
conda activate nedo
```

Optional dependencies for rendering videos:

```bash
python -m pip install pyvista imageio-ffmpeg
```

## Inference

### Pretrained Checkpoint

The pretrained checkpoint (`checkpoints/2026-12-05.pt`) was trained fully self-supervised for 500,000 steps on 15 single-layer garments and 56 human motion sequences, taking ~~98 minutes~~ **48 minutes and 47 seconds** on a single NVIDIA RTX 4090. Additional checkpoints will be released in the future.

### Examples

Download [nedo-examples.zip](https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=0) and unpack it next to `nedo/`:

```text
path/to/workspace/
├── nedo/
└── nedo-examples/
```

Then run the following commands:

```bash
# Climbing stairs with two garments
python infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-05.pt --output outputs/two-layers
python render.py outputs/two-layers

# Playing basketball with three garments
python infer.py --config examples/configs/basketball.yaml --weights checkpoints/2026-12-05.pt --output outputs/basketball
python render.py outputs/basketball

# Breakdancing with three garments
python infer.py --config examples/configs/breakdancing.yaml --weights checkpoints/2026-12-05.pt --output outputs/breakdancing
python render.py outputs/breakdancing

# Jumping with a sleeveless dress
python infer.py --config examples/configs/jump.yaml --weights checkpoints/2026-12-05.pt --output outputs/jump
python render.py outputs/jump

# Ballet with two garments
python infer.py --config examples/configs/ballet.yaml --weights checkpoints/2026-12-05.pt --output outputs/ballet
python render.py outputs/ballet

# Five cloth sheets on a rotating sphere
python infer.py --config examples/configs/sphere.yaml --weights checkpoints/2026-12-05.pt --output outputs/sphere
python render.py outputs/sphere

# Twisting a cloth mesh
python infer.py --config examples/configs/twist.yaml --weights checkpoints/2026-12-05.pt --output outputs/twist
python render.py outputs/twist

# Folding a T-shirt with a Franka robot
python infer.py --config examples/configs/franka.yaml --weights checkpoints/2026-12-05.pt --output outputs/franka
python render.py outputs/franka

# Rumba with a dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/rumba.yaml --weights checkpoints/2026-12-05.pt --output outputs/rumba
python render.py outputs/rumba

# High kick with a multi-layer dress stitched from multiple panels (unseen stitching energy)
python infer.py --config examples/configs/kick.yaml --weights checkpoints/2026-12-05.pt --output outputs/kick
python render.py outputs/kick

# Dropping a squishy ball onto the ground (unseen volumetric elasticity)
python infer.py --config examples/configs/squishy-ball.yaml --weights checkpoints/2026-12-05.pt --output outputs/squishy-ball
python render.py outputs/squishy-ball

# Recovering a volumetric teapot from random vertex positions (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-random.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-random
python render.py outputs/teapot-random

# Recovering a volumetric teapot from a flattened plane (unseen volumetric elasticity)
python infer.py --config examples/configs/teapot-flat.yaml --weights checkpoints/2026-12-05.pt --output outputs/teapot-flat
python render.py outputs/teapot-flat

# Hanging volumetric beam with a 100:1 mass ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-mass-ratio.yaml --weights checkpoints/2026-12-05.pt --output outputs/beam-mass-ratio
python render.py outputs/beam-mass-ratio

# Cantilever volumetric beam with a 100:1 stiffness ratio (unseen volumetric elasticity)
python infer.py --config examples/configs/beam-stiffness-ratio.yaml --weights checkpoints/2026-12-05.pt --output outputs/beam-stiffness-ratio
python render.py outputs/beam-stiffness-ratio
```

## Training

### Training Data

Training uses 15 garment assets from [HOOD](https://github.com/dolorousrtur/hood) and [ContourCraft](https://github.com/dolorousrtur/ContourCraft), 56 human motion sequences from [VTO-Dataset](https://github.com/isantesteban/vto-dataset), and the [SMPL](https://smpl.is.tue.mpg.de) body model.

1. Download [hood_data.zip](https://drive.google.com/file/d/1RdA4L6Fy50VsKZ8k7ySp5ps5YtWoHSgs/view?usp=sharing) and [ccraft_data.zip](https://drive.google.com/file/d/1NfxAeaC2va8TWMjiO_gbAcVPnZ8BYFPD/view?usp=sharing).
2. Download `SMPL_python_v.1.1.0.zip` from [SMPL](https://smpl.is.tue.mpg.de).
3. Clone `vto-dataset`:

   ```bash
   git clone https://github.com/isantesteban/vto-dataset.git
   ```

Unpack the archives and place all datasets under a `datasets/` directory next to `nedo/`:

```text
path/to/workspace/
├── nedo/
└── datasets/
    ├── SMPL_python_v.1.1.0/
    ├── hood_data/
    ├── ccraft_data/
    └── vto-dataset/
```

Then prepare the cached garment meshes and motion sequences:

```bash
python prepare_data.py --config train.yaml
```

### Start Training

In our test, training takes 48 minutes on a single NVIDIA RTX 4090, using ~9-10 GB of GPU memory.

```bash
python train.py --config train.yaml --output outputs/train

# Resume
python train.py --config train.yaml --output outputs/train --resume outputs/train/checkpoint.pt
```

## Repository Structure

```text
nedo/
├── checkpoints/        # Pretrained weights
├── examples/           # Scene configs and builders
├── nedo/               # Core library
│   ├── collision/      # Broad-phase, body BVH, and DAT
│   ├── energy/         # Elasticity, contact, and stitches
│   ├── nn/             # Neural network
│   ├── solver/         # Solver and CUDA Graph
│   └── train/          # Self-supervised training loop, dataset, and SMPL helpers
├── config.yaml         # Default configuration
├── train.yaml          # Training configuration
├── prepare_data.py     # Training data preparation entrypoint
├── train.py            # Training entrypoint
├── infer.py            # Inference entrypoint
└── render.py           # Rollout renderer
```

## Citation

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```

## Acknowledgements

The Divide and Truncate (DAT) implementation in `nedo/collision/` is adapted from [Newton](https://github.com/newton-physics/newton).

The inference examples use assets from [Gaia](https://github.com/AnkaChan/Gaia), [D-LAYERS](https://github.com/ftbabi/D-LAYERS_ICCV2023), [Codim-IPC](https://github.com/ipc-sim/Codim-IPC), [Newton](https://github.com/newton-physics/newton), and [ContourCraft](https://github.com/dolorousrtur/ContourCraft). The pretrained checkpoint was trained on data from [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), and [VTO-Dataset](https://github.com/isantesteban/vto-dataset).

## License

This repository is licensed under [Apache License 2.0](LICENSE).
