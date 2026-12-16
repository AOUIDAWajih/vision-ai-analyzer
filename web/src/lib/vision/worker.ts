/// <reference lib="webworker" />
// Inference worker: owns ONNX Runtime Web, the model cache and the sessions,
// so the page never freezes while a model runs.
import type * as ORT from "onnxruntime-web";
import {
  centerCropBox,
  decodeYolo,
  letterboxGeometry,
  median,
  percentile,
  rgbaToChw,
  segmentationMap,
  topK,
} from "./processing";
import type { AnalysisResult, Backend, BackendChoice, BenchmarkResult, ModelInfo } from "./types";
import type { WorkerRequest, WorkerResponse } from "./protocol";

declare const self: DedicatedWorkerGlobalScope;

const CACHE = "vision-models-v1";
const now = () => performance.now();
let ortPromise: Promise<typeof ORT> | null = null;

function loadOrt(): Promise<typeof ORT> {
  // Loaded from /ort/ at run time (copied from node_modules), not bundled:
  // the runtime then finds its .wasm/.mjs siblings itself.
  ortPromise ??= (async () => {
    const url = new URL("/ort/ort.webgpu.min.mjs", self.location.origin).href;
    const ort: typeof ORT = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ url);
    ort.env.wasm.wasmPaths = new URL("/ort/", self.location.origin).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.logLevel = "error";
    return ort;
  })();
  return ortPromise;
}

const post = (msg: WorkerResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

async function webgpuAvailable(): Promise<boolean> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu) return false;
  try {
    return (await gpu.requestAdapter()) != null;
  } catch {
    return false;
  }
}

async function modelBytes(m: ModelInfo, requestId: number): Promise<Uint8Array> {
  const url = new URL(`/models/${m.file}?v=${m.sha256.slice(0, 12)}`, self.location.origin).href;
  const cache = "caches" in self ? await caches.open(CACHE).catch(() => null) : null;
  const hit = await cache?.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());

  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`model download failed: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || m.sizeBytes;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    post({ type: "progress", id: requestId, modelId: m.id, loaded, total, phase: "download" });
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  await cache?.put(url, new Response(out.slice())).catch(() => undefined);
  return out;
}

interface Loaded {
  session: ORT.InferenceSession;
  backend: Backend;
  ms: number;
}
const sessions = new Map<string, Promise<Loaded>>();
const labelsCache = new Map<string, Promise<string[]>>();

function labels(m: ModelInfo): Promise<string[]> {
  let p = labelsCache.get(m.id);
  if (!p) {
    p = fetch(new URL(`/models/${m.labels}`, self.location.origin)).then((r) => r.json());
    labelsCache.set(m.id, p);
  }
  return p;
}

async function createSession(m: ModelInfo, choice: BackendChoice, requestId: number): Promise<Loaded> {
  const ort = await loadOrt();
  const t0 = now();
  const bytes = await modelBytes(m, requestId);
  const order: Backend[] =
    choice === "wasm" ? ["wasm"] : choice === "webgpu" ? ["webgpu"] : (await webgpuAvailable()) ? ["webgpu", "wasm"] : ["wasm"];
  let lastError: unknown;
  for (const backend of order) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: [backend],
        graphOptimizationLevel: "all",
      });
      return { session, backend, ms: now() - t0 };
    } catch (err) {
      lastError = err;
    }
  }
  throw new Error(`could not create a ${order.join("/")} session: ${String(lastError)}`);
}

function getSession(m: ModelInfo, choice: BackendChoice, requestId: number) {
  const key = `${m.id}:${choice}`;
  let p = sessions.get(key);
  if (!p) {
    p = createSession(m, choice, requestId);
    p.catch(() => sessions.delete(key));
    sessions.set(key, p);
  }
  return p;
}

function pixels(bitmap: ImageBitmap, w: number, h: number, draw: (ctx: OffscreenCanvasRenderingContext2D) => void) {
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  draw(ctx);
  return ctx.getImageData(0, 0, w, h).data;
}

/** Image -> input tensor data, following the model's resize policy. */
function preprocess(m: ModelInfo, bitmap: ImageBitmap) {
  const { width: W, height: H, mean, std } = m.input;
  if (m.input.resize === "letterbox") {
    const g = letterboxGeometry(bitmap.width, bitmap.height, W);
    const pad = m.input.pad ?? 114;
    const rgba = pixels(bitmap, W, H, (ctx) => {
      ctx.fillStyle = `rgb(${pad},${pad},${pad})`;
      ctx.fillRect(0, 0, W, H);
      ctx.drawImage(bitmap, g.padX, g.padY, g.width, g.height);
    });
    return { data: rgbaToChw(rgba, W, H, mean, std), letterbox: g };
  }
  if (m.input.resize === "shorter-side-256-center-crop") {
    const c = centerCropBox(bitmap.width, bitmap.height, 256, W);
    const rgba = pixels(bitmap, W, H, (ctx) => ctx.drawImage(bitmap, c.x, c.y, c.w, c.h, 0, 0, W, H));
    return { data: rgbaToChw(rgba, W, H, mean, std) };
  }
  const rgba = pixels(bitmap, W, H, (ctx) => ctx.drawImage(bitmap, 0, 0, W, H));
  return { data: rgbaToChw(rgba, W, H, mean, std) };
}

async function analyze(req: Extract<WorkerRequest, { type: "analyze" }>) {
  const { model: m, bitmap, options } = req;
  const fresh = !sessions.has(`${m.id}:${req.backend}`);
  const { session, backend, ms } = await getSession(m, req.backend, req.id);
  const names = await labels(m);
  const ort = await loadOrt();

  let t = now();
  const pre = preprocess(m, bitmap);
  const input = new ort.Tensor("float32", pre.data, [1, 3, m.input.height, m.input.width]);
  const preprocessMs = now() - t;

  t = now();
  const outputs = await session.run({ [session.inputNames[0]]: input });
  const inferenceMs = now() - t;
  const out = outputs[session.outputNames[0]];
  const data = (await out.getData()) as Float32Array;

  t = now();
  const common = {
    modelId: m.id,
    backend,
    image: { width: bitmap.width, height: bitmap.height },
  };
  let result: AnalysisResult;
  const transfer: Transferable[] = [];
  if (m.task === "detection") {
    const dets = decodeYolo(data, out.dims, pre.letterbox!, bitmap.width, bitmap.height, options.confidence, options.iou);
    result = {
      ...common,
      task: "detection",
      detections: dets.map((d) => ({ ...d, label: names[d.class] })),
      timings: { preprocess: preprocessMs, inference: inferenceMs, postprocess: 0 },
    };
  } else if (m.task === "classification") {
    result = {
      ...common,
      task: "classification",
      predictions: topK(data, 5).map((p) => ({ ...p, label: names[p.class] })),
      timings: { preprocess: preprocessMs, inference: inferenceMs, postprocess: 0 },
    };
  } else {
    const seg = segmentationMap(data, out.dims);
    transfer.push(seg.map.buffer);
    result = {
      ...common,
      task: "segmentation",
      areas: seg.areas.map((a) => ({ ...a, label: names[a.class] })),
      mask: { width: seg.width, height: seg.height, data: seg.map },
      timings: { preprocess: preprocessMs, inference: inferenceMs, postprocess: 0 },
    };
  }
  result.timings.postprocess = now() - t;
  if (fresh) result.timings.load = ms;
  input.dispose();
  out.dispose();
  bitmap.close();
  post({ type: "result", id: req.id, result }, transfer);
}

async function benchmark(req: Extract<WorkerRequest, { type: "benchmark" }>) {
  const { model: m, bitmap } = req;
  const ort = await loadOrt();
  // A dedicated session: the benchmark measures creation too, and never reuses a warm one.
  const { session, backend, ms } = await createSession(m, req.backend, req.id);
  const pre = preprocess(m, bitmap);
  bitmap.close();
  const feeds = { [session.inputNames[0]]: new ort.Tensor("float32", pre.data, [1, 3, m.input.height, m.input.width]) };
  for (let i = 0; i < req.warmup; i++) {
    const o = await session.run(feeds);
    await o[session.outputNames[0]].getData();
  }
  const runs: number[] = [];
  for (let i = 0; i < req.runs; i++) {
    const t = now();
    const o = await session.run(feeds);
    await o[session.outputNames[0]].getData(); // include the copy back to the CPU (WebGPU)
    runs.push(now() - t);
    post({ type: "progress", id: req.id, modelId: m.id, loaded: i + 1, total: req.runs, phase: "run" });
  }
  await session.release();
  const result: BenchmarkResult = {
    modelId: m.id,
    backend,
    runs,
    median: median(runs),
    p90: percentile(runs, 90),
    min: Math.min(...runs),
    sessionMs: ms,
    threads: backend === "wasm" ? (ort.env.wasm.numThreads ?? 1) : 0,
  };
  post({ type: "benchmark", id: req.id, result });
}

// Jobs run one at a time: ONNX Runtime refuses to create two WebGPU sessions
// concurrently, and parallel runs would only fight for the same device anyway.
let queue: Promise<void> = Promise.resolve();

self.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const req = e.data;
  if (req.type === "env") void handle(req);
  else queue = queue.then(() => handle(req));
};

async function handle(req: WorkerRequest) {
  try {
    if (req.type === "analyze") await analyze(req);
    else if (req.type === "benchmark") await benchmark(req);
    else if (req.type === "env") {
      const ort = await loadOrt();
      post({
        type: "env",
        id: req.id,
        env: {
          webgpu: await webgpuAvailable(),
          crossOriginIsolated: self.crossOriginIsolated,
          threads: ort.env.wasm.numThreads ?? 1,
          ortVersion: ort.env.versions?.web ?? "unknown",
          cores: navigator.hardwareConcurrency || 1,
        },
      });
    }
  } catch (err) {
    post({ type: "error", id: req.id, message: err instanceof Error ? err.message : String(err) });
  }
}
