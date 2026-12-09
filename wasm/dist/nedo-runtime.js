// NeDO in-browser runtime: createRuntime() -> { download, probe, run, cancel, pause, resume, importScene }.
// The solver (Warp-generated CPU kernels + C++ step loop + network, compiled to WASM with SIMD and pthreads) runs in a
// module Worker (nedo-worker.js -> nedo-core.js/.wasm). Threads need cross-origin isolation (COOP same-origin + COEP
// require-corp) for SharedArrayBuffer; without it the single-thread build nedo-core-st.js/.wasm runs. Files: this directory (/nedo/runtime/) and scene packs in ../scenes/.

const DEFAULT_WEIGHTS = new URL("nedo-weights-2026-12-08.bin", import.meta.url);
const MAX_THREADS = 8;

async function fetchBytes(url, part, onProgress, signal) {
  const res = await fetch(url, { signal });
  if (!res.ok) {
    const e = new Error(`${url}: HTTP ${res.status}`);
    e.status = res.status;
    throw e;
  }
  const total = Number(res.headers.get("content-length")) || 0; // compressed size when gzipped: clamp below
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress?.({ part, loaded, total: Math.max(total, loaded) });
  }
  const out = new Uint8Array(loaded);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  onProgress?.({ part, loaded, total: loaded });
  return out;
}

export function createRuntime(cfg = {}) {
  // scene packs: <scenesUrl><scene>.nsp (and <scene>-<steps>.nsp); default ../scenes/ next to this module
  const SCENES = new URL(cfg.scenesUrl || "../scenes/", import.meta.url);
  // no SharedArrayBuffer without cross-origin isolation: fall back to the single-thread build
  const single = !globalThis.crossOriginIsolated;
  const maxThreads = single ? 1 : Math.max(1, Math.min(cfg.threads || navigator.hardwareConcurrency || 4, MAX_THREADS));
  // The site's default weights URL is the torch .pt on Hugging Face, which a browser cannot load: use the
  // NDW1 export of the same checkpoint served next to this module instead.
  const weightsUrl = !cfg.weightsUrl || /\.pt($|\?)/.test(cfg.weightsUrl) ? DEFAULT_WEIGHTS : cfg.weightsUrl;
  let worker = null;
  let nextId = 1;
  const pending = new Map();
  const scenes = new Map(); // url -> Uint8Array
  let loadedScene = null; // key of the scene inside the worker

  const call = (type, payload = {}, transfer = [], handlers = {}) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject, ...handlers });
      worker.postMessage({ id, type, ...payload }, transfer);
    });

  const onMessage = ({ data: m }) => {
    const p = pending.get(m.id);
    if (!p) return;
    if (m.type === "frame") p.frame?.(m.frame);
    else if (m.type === "progress") p.progress?.(m.progress);
    else {
      pending.delete(m.id);
      if (m.type === "result") p.resolve(m.data);
      else {
        const e = new Error(m.message);
        e.name = m.name || "Error";
        p.reject(e);
      }
    }
  };

  const threadsFor = (opts) => Math.max(1, Math.min(opts?.threads || maxThreads, maxThreads));

  const customs = new Map(); // imported scene name -> { obj: Uint8Array, body, options }
  let customCount = 0;

  async function ensureScene(opts) {
    const custom = customs.get(opts.scene);
    if (custom) {
      const key = `custom:${opts.scene}#${opts.steps}`;
      if (loadedScene === key) return null;
      await ensureScene({ ...opts, scene: custom.body });
      const o = custom.options;
      const obj = custom.obj.slice();
      const report = await call("import", {
        obj: obj.buffer,
        scale: o.scale ?? 0,
        offset: o.offset ?? [0, 0, 0],
        weld: o.weld ?? 1e-5,
        maxVertices: o.maxVertices ?? 40000,
      }, [obj.buffer]);
      loadedScene = key;
      return report;
    }
    // short runs use a pack cut to that many steps (<scene>-<steps>.nsp) when one exists, else the full pack
    const candidates =
      opts.steps === "full" ? [`${opts.scene}.nsp`] : [`${opts.scene}-${opts.steps}.nsp`, `${opts.scene}.nsp`];
    const limit = opts.steps === "full" ? 0 : opts.steps;
    for (const name of candidates) {
      const url = new URL(name, SCENES).href;
      const key = `${url}#${limit}`;
      if (loadedScene === key) return;
      let bytes = scenes.get(url);
      if (!bytes) {
        try {
          bytes = await fetchBytes(url);
        } catch (e) {
          if (e.status === 404 && name !== candidates[candidates.length - 1]) continue;
          throw e;
        }
        scenes.set(url, bytes);
      }
      const copy = bytes.slice();
      await call("scene", { bytes: copy.buffer, steps: limit }, [copy.buffer]);
      loadedScene = key;
      return;
    }
  }

  return {
    async download(onProgress, signal) {
      if (worker) return;
      const core = single ? "nedo-core-st" : "nedo-core";
      const [wasm, weights] = await Promise.all([
        fetchBytes(new URL(`${core}.wasm`, import.meta.url), "runtime", onProgress, signal),
        fetchBytes(weightsUrl, "weights", onProgress, signal),
      ]);
      worker = new Worker(new URL("nedo-worker.js", import.meta.url), { type: "module", name: "nedo" });
      worker.onmessage = onMessage;
      worker.onerror = (e) => {
        for (const p of pending.values()) p.reject(new Error(e.message || "NeDO worker failed"));
        pending.clear();
      };
      try {
        await call("init", { core, wasm: wasm.buffer, weights: weights.buffer }, [wasm.buffer, weights.buffer]);
      } catch (e) {
        worker.terminate();
        worker = null;
        throw e;
      }
    },

    async probe(opts, steps = 20) {
      if (!worker) throw new Error("download() first");
      await ensureScene(opts);
      const r = await call("probe", { threads: threadsFor(opts), steps });
      // phases: ms/step per solver phase over the probe (extra field, not in the site's interface)
      return { msPerStep: r.msPerStep, phases: r.phases, scene: { scene: opts.scene, ...r.scene } };
    },

    async run(opts, onFrame, onProgress) {
      if (!worker) throw new Error("download() first");
      await ensureScene(opts);
      return call("run", { threads: threadsFor(opts) }, [], { frame: onFrame, progress: onProgress });
    },

    // Custom scene (v1): a garment OBJ draped on one of our bodies with its motion. files: File, Blob, ArrayBuffer,
    // string or an array of them (the first .obj is used). options: { body: "rumba" (a scene pack name),
    // steps: 300 | "full", scale (0 = guess m/cm/mm), offset: [x, y, z] metres, weld (metres, 1e-5),
    // maxVertices (40000) }. Returns { scene, report }; pass { scene } to probe() and run() like a built-in scene.
    async importScene(files, options = {}) {
      if (!worker) throw new Error("download() first");
      const list = Array.isArray(files) ? files : [files];
      const pick = list.find((f) => typeof f === "string" || f instanceof ArrayBuffer || !f.name || /\.obj$/i.test(f.name));
      if (!pick) throw new Error("v1 imports a garment as OBJ (glTF/GLB comes with v2)");
      const obj =
        typeof pick === "string" ? new TextEncoder().encode(pick)
        : pick instanceof ArrayBuffer ? new Uint8Array(pick)
        : new Uint8Array(await pick.arrayBuffer());
      const scene = `custom-${++customCount}`;
      const body = options.body || "rumba";
      customs.set(scene, { obj, body, options });
      try {
        const report = await ensureScene({ scene, steps: options.steps ?? 300 });
        return { scene, body, report };
      } catch (e) {
        customs.delete(scene);
        throw e;
      }
    },

    cancel() {
      worker?.postMessage({ type: "cancel" });
    },
    pause() {
      worker?.postMessage({ type: "pause" });
    },
    resume() {
      worker?.postMessage({ type: "resume" });
    },
  };
}
