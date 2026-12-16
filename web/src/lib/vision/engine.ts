// Main-thread client of the inference worker (promise per request).
import type { AnalyzeOptions, RuntimeEnv, WorkerRequest, WorkerResponse } from "./protocol";
import type { AnalysisResult, BackendChoice, BenchmarkResult, Manifest, ModelInfo } from "./types";

type Progress = (loaded: number, total: number, phase: "download" | "run") => void;
interface Pending {
  resolve: (v: never) => void;
  reject: (e: Error) => void;
  onProgress?: Progress;
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, Pending>();

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
    const msg = e.data;
    const p = pending.get(msg.id);
    if (!p) return;
    if (msg.type === "progress") return p.onProgress?.(msg.loaded, msg.total, msg.phase ?? "download");
    pending.delete(msg.id);
    if (msg.type === "error") p.reject(new Error(msg.message));
    else if (msg.type === "result") p.resolve(msg.result as never);
    else if (msg.type === "benchmark") p.resolve(msg.result as never);
    else if (msg.type === "env") p.resolve(msg.env as never);
  };
  worker.onerror = (e) => {
    for (const p of pending.values()) p.reject(new Error(e.message || "inference worker crashed"));
    pending.clear();
    worker = null;
  };
  return worker;
}

type WithoutId<T> = T extends unknown ? Omit<T, "id"> : never;

function request<T>(msg: WithoutId<WorkerRequest>, transfer: Transferable[] = [], onProgress?: Progress): Promise<T> {
  const id = nextId++;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: resolve as (v: never) => void, reject, onProgress });
    getWorker().postMessage({ ...msg, id }, transfer);
  });
}

let manifestPromise: Promise<Manifest> | null = null;
export function loadManifest(): Promise<Manifest> {
  manifestPromise ??= fetch("/models/manifest.json").then((r) => {
    if (!r.ok) throw new Error(`manifest: HTTP ${r.status}`);
    return r.json();
  });
  return manifestPromise;
}

export const runtimeEnv = () => request<RuntimeEnv>({ type: "env" });

export async function analyze(
  model: ModelInfo,
  source: ImageBitmapSource,
  backend: BackendChoice,
  options: AnalyzeOptions,
  onProgress?: Progress,
): Promise<AnalysisResult> {
  const bitmap = await createImageBitmap(source);
  return request<AnalysisResult>({ type: "analyze", model, backend, bitmap, options }, [bitmap], onProgress);
}

export async function benchmark(
  model: ModelInfo,
  source: ImageBitmapSource,
  backend: BackendChoice,
  runs: number,
  warmup: number,
  onProgress?: Progress,
): Promise<BenchmarkResult> {
  const bitmap = await createImageBitmap(source);
  return request<BenchmarkResult>({ type: "benchmark", model, backend, bitmap, runs, warmup }, [bitmap], onProgress);
}
