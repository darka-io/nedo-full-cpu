// NeDO runtime worker: owns the WASM module (nedo-core.js) and its pthread pool. Messages from nedo-runtime.js:
//   init {core, wasm, weights} | import {obj, scale, offset, weld, maxVertices} | scene {bytes, steps} | probe {threads, steps} | run {threads} | pause | resume | cancel

let M = null;
const ctl = { cancel: false, paused: false };

const check = (rc) => {
  if (!rc) return;
  const msg = M.UTF8ToString(M._nedo_error());
  const e = new Error(msg);
  if (msg === "OutOfMemory") e.name = "OutOfMemory";
  throw e;
};

const copyIn = (buffer) => {
  const u = new Uint8Array(buffer);
  const p = M._malloc(u.length);
  if (!p) {
    const e = new Error("out of memory loading data");
    e.name = "OutOfMemory";
    throw e;
  }
  M.HEAPU8.set(u, p);
  return [p, u.length];
};

// copies out of the shared heap (the page's arrays must not alias wasm memory)
const f32 = (ptr, n) => new Float32Array(M.HEAPF32.buffer, ptr, n).slice();
const u32 = (ptr, n) => new Uint32Array(M.HEAP32.buffer, ptr, n).slice();

function info() {
  const p = M._malloc(32);
  M._nedo_info(p);
  const v = Array.from(new Int32Array(M.HEAP32.buffer, p, 8));
  M._free(p);
  const [clothCount, bodyCount, clothFaces, bodyFaces, totalSteps, saveStride, frame, threads] = v;
  return { clothCount, bodyCount, clothFaces, bodyFaces, totalSteps, saveStride, frame, threads };
}

const tick = () => new Promise((r) => setTimeout(r, 0));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function handle(m) {
  switch (m.type) {
    case "init": {
      const { default: createNedoCore } = await import(`./${m.core}.js`);
      M = await createNedoCore({ wasmBinary: m.wasm });
      const [p, n] = copyIn(m.weights);
      check(M._nedo_load_weights(p, n));
      return {};
    }
    case "scene": {
      const [p, n] = copyIn(m.bytes);
      check(M._nedo_load_scene(p, n, m.steps || 0));
      return {};
    }
    case "import": {
      const [p, n] = copyIn(m.obj);
      const [ox, oy, oz] = m.offset;
      check(M._nedo_import_obj(p, n, m.scale, ox, oy, oz, m.weld, m.maxVertices));
      return JSON.parse(M.UTF8ToString(M._nedo_report()));
    }
    case "probe": {
      check(M._nedo_reset(m.threads));
      const i = info();
      const scene = {
        totalSteps: i.totalSteps,
        saveStride: i.saveStride,
        frameDt: M._nedo_dt() * i.saveStride,
        clothFaces: u32(M._nedo_cloth_faces(), i.clothFaces * 3),
        bodyFaces: u32(M._nedo_body_faces(), i.bodyFaces * 3),
        clothCount: i.clothCount,
        bodyCount: i.bodyCount,
        cloth0: f32(M._nedo_cloth0(), i.clothCount * 3),
        body0: f32(M._nedo_body(), i.bodyCount * 3),
      };
      const steps = Math.min(m.steps || 20, i.totalSteps);
      const warm = Math.min(2, steps - 1); // the first steps build the BVHs and contact buffers
      let t0 = performance.now();
      for (let s = 0; s < steps; s++) {
        if (s === warm) t0 = performance.now();
        check(M._nedo_step());
      }
      const msPerStep = (performance.now() - t0) / Math.max(1, steps - warm);
      const tp = M._malloc(48);
      M._nedo_timers(tp);
      const phases = Object.fromEntries(["body", "predict", "detect", "project", "gradient", "network"]
        .map((k, j) => [k, Math.round((M.HEAPF64[tp / 8 + j] * 1000) / steps)]));
      M._free(tp);
      return { msPerStep, threads: i.threads, phases, scene };
    }
    case "run": {
      ctl.cancel = false;
      ctl.paused = false;
      check(M._nedo_reset(m.threads));
      const i = info();
      const started = performance.now();
      let timed = 0;
      let timedSteps = 0;
      for (let step = 1; step <= i.totalSteps; step++) {
        while (ctl.paused && !ctl.cancel) await sleep(100);
        if (ctl.cancel) return { status: "cancelled", steps: step - 1, seconds: (performance.now() - started) / 1000 };
        const t = performance.now();
        check(M._nedo_step());
        const dt = performance.now() - t;
        if (step > 2) {
          timed += dt;
          timedSteps++;
        }
        if (step % i.saveStride === 0 || step === i.totalSteps) {
          const cloth = f32(M._nedo_cloth(), i.clothCount * 3);
          const body = f32(M._nedo_body(), i.bodyCount * 3);
          postMessage({ id: m.id, type: "frame", frame: { step, cloth, body } }, [cloth.buffer, body.buffer]);
        }
        const msPerStep = timedSteps ? timed / timedSteps : dt;
        postMessage({
          id: m.id,
          type: "progress",
          progress: { step, totalSteps: i.totalSteps, msPerStep, elapsedMs: performance.now() - started },
        });
        await tick(); // let pause/cancel messages in
      }
      return { status: "complete", steps: i.totalSteps, seconds: (performance.now() - started) / 1000 };
    }
  }
  throw new Error(`unknown message ${m.type}`);
}

self.onmessage = async ({ data: m }) => {
  if (m.type === "cancel") return void (ctl.cancel = true);
  if (m.type === "pause") return void (ctl.paused = true);
  if (m.type === "resume") return void (ctl.paused = false);
  try {
    const data = await handle(m);
    const transfer = [];
    if (data?.scene) for (const k of ["clothFaces", "bodyFaces", "cloth0", "body0"]) transfer.push(data.scene[k].buffer);
    postMessage({ id: m.id, type: "result", data }, transfer);
  } catch (e) {
    const oom = e instanceof RangeError || /out of memory|OutOfMemory/i.test(String(e?.message));
    postMessage({ id: m.id, type: "error", name: oom ? "OutOfMemory" : e?.name || "Error", message: String(e?.message || e) });
  }
};
