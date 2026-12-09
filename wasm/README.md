# NeDO in the browser (WebAssembly)

The same NeDO solver and network as the CPU port, compiled to WebAssembly. It runs in a browser tab with no GPU and
no server: a no-WebGPU fallback for browser NeDO projects. It uses the Warp-generated C++ of the NeDO kernels and Warp's
BVH and mesh code, plus a C++ step loop and network. SIMD128 and up to 8 threads (pthreads), or one thread where the page
is not cross-origin isolated.

**Parity with the CPU port** (rumba, `2026-12-08.pt`):

- The body query, the prediction and the DAT projection are bit-exact against the Python CPU port.
- 99.7% of the gradient values are bit-exact; the largest difference is 1.4e-10 relative.
- The network update differs by at most 3.1e-6 relative (summation order).
- At step 100 the per-vertex drift is 1.3–1.7 mm mean and 13–20 mm max. That is the same size as the CPU port's own
  8-thread vs 1-thread difference (1.8 mm mean, 18 mm max).

**Speed** (rumba, 15,656 cloth vertices, first 300 steps; Xeon E5-2683 v3 workstation under other load):

| Browser | Threads | ms/step |
|---|---|---|
| Chromium 136 | 8 | 353–359 |
| Firefox 137 (Mozilla release build) | 8 | 410 |
| Chromium 136, single-thread build (page not cross-origin isolated) | 1 | 2101 |

On a Ryzen 7 7840HS under load, the same WASM ran at ~330 ms/step under Node, against 200 for native C++.
Playwright's bundled Firefox has no optimizing WebAssembly compiler and runs this code 8–10× slower. Benchmark Firefox
with a Mozilla build.

## Files (`dist/`)

| File | Bytes | |
|---|---|---|
| `nedo-runtime.js` | 7,997 | ES module: `createRuntime()` |
| `nedo-worker.js` | 5,586 | module Worker that owns the WASM |
| `nedo-core.js`, `nedo-core.wasm` | 26,998 + 298,724 | SIMD + pthreads build |
| `nedo-core-st.js`, `nedo-core-st.wasm` | 13,438 + 289,807 | single-thread build |
| `nedo-weights-2026-12-08.bin` | 456,088 | `checkpoints/2026-12-08.pt` as float32 (research use only, see below). Not in this GitHub repo: `hf download darkaIO/nedo-full-cpu wasm/dist/nedo-weights-2026-12-08.bin --local-dir .` |

Serve the folder as it is: the module finds its siblings by its own URL.

You also need a **scene pack**, `<scene>.nsp`, holding the cloth, the body motion and the solver setup. None is shipped:
the example data is research-only. Export one from an upstream example scene (garment scenes need
`../nedo-examples/`, see the main README):

```bash
NEDO_DEVICE=cpu python wasm/tools/export.py --config examples/configs/rumba.yaml \
    --weights checkpoints/2026-12-08.pt --out scenes --mode pack                    # scenes/rumba.nsp (28 MB)
# add --pack-steps 300 for a pack cut to the first 300 steps: scenes/rumba-300.nsp (13 MB, 6.9 MB gzipped)
# --mode weights writes the weights .bin for another checkpoint
```

## Usage

```js
import { createRuntime } from "/nedo/runtime/nedo-runtime.js";

const rt = createRuntime({ threads: navigator.hardwareConcurrency, scenesUrl: "/nedo/scenes/" }); // capped at 8
await rt.download((p) => console.log(p.part, p.loaded, "/", p.total));      // core .wasm + weights
const opts = { scene: "rumba", steps: 300 };                                  // or steps: "full"
const { msPerStep, scene } = await rt.probe(opts, 20);                        // loads rumba-300.nsp, times 20 steps
console.log(`${scene.clothCount} cloth vertices, ~${(msPerStep * scene.totalSteps / 1000) | 0} s`);

// scene.clothFaces / scene.bodyFaces: Uint32Array triangles; scene.cloth0 / scene.body0: frame 0 positions
const frames = [];
const result = await rt.run(opts, (f) => {
  // every scene.saveStride steps (12 = 25 fps at frameDt 0.04 s): Float32Array xyz in metres, y up
  frames.push(f);          // f.step, f.cloth (clothCount * 3), f.body (bodyCount * 3)
}, (p) => console.log(`step ${p.step}/${p.totalSteps}, ${p.msPerStep.toFixed(0)} ms/step`));
console.log(result.status, result.steps, result.seconds);                     // "complete" or "cancelled"

// any time during run(): rt.pause(); rt.resume(); rt.cancel();
```

`importScene(fileOrText, { body: "rumba", steps: 300 })` builds a scene from your own garment OBJ on one of the bodies
you have a pack for, in the browser. It returns `{ scene, report }`; pass `{ scene }` to `probe` and `run`. Version 1
takes a plain mesh: no panels, no stitches, and the body pack's material.

`probe()` and `run()` reject with `e.name === "OutOfMemory"` when the 512 MB WASM heap runs out. Without
`crossOriginIsolated` the runtime uses the single-thread build by itself (`threads` is then 1).

## Headers

Threads need `SharedArrayBuffer`, so the page must be cross-origin isolated:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Send them on the HTML page; the workers and `.wasm` must be same-origin, or be served with
`Cross-Origin-Resource-Policy`. Serve `.wasm` as `application/wasm`. Without these headers everything still works, about
6× slower on one thread.

## Building from source

Needs Emscripten (tested with emsdk 7.0.4) and the CPU install from the main README (Python, torch, `warp-lang==1.18.0`).

```bash
python tools/patch_warp_cpu_atomics.py
# one rumba step compiles every kernel the runtime needs into Warp's kernel cache
NEDO_DEVICE=cpu NEDO_CPU_THREADS=2 python wasm/tools/export.py --config examples/configs/rumba.yaml \
    --weights checkpoints/2026-12-08.pt --out wasm/out --mode profile --steps 1 --warmup 0
wasm/tools/collect_warp.sh          # Warp headers + generated kernel C++ -> wasm/warp, wasm/gen
wasm/build.sh                       # -> wasm/dist/nedo-core{,-st}.{js,wasm}
```

`-ffp-contract=off` is required: Clang's default FMA contraction changes results (one contact pair was lost on rumba).
`src/api.cpp` is the C API that the worker calls. `tools/export.py` also writes the parity reference data (`--mode
export,trace`).

## Licence

The code in `wasm/` is Apache-2.0, like the rest of this repository. The compiled core includes NVIDIA Warp 1.18.0
(Apache-2.0) and third-party code from Warp's headers (MIT, CC0). See `NOTICE` at the repository root. The weights file
`nedo-weights-2026-12-08.bin` is the upstream NeDO checkpoint in another format. It is **for non-commercial research use
only**, like the checkpoint ([zhojyu/nedo#3](https://github.com/zhojyu/nedo/issues/3)).
