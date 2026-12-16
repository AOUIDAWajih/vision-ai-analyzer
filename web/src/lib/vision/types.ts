export type Task = "detection" | "classification" | "segmentation";
export type Backend = "webgpu" | "wasm";
export type BackendChoice = Backend | "auto";

export interface Metric {
  dataset: string;
  name: string;
  value: number;
  source: string;
}

export interface ModelInfo {
  id: string;
  task: Task;
  name: string;
  weights: string;
  dataset: string;
  params: number;
  gflops: number | null;
  file: string;
  labels: string;
  sizeBytes: number;
  sha256: string;
  opset: number;
  license: string;
  source: string;
  metrics: Metric[];
  input: {
    width: number;
    height: number;
    resize: "letterbox" | "shorter-side-256-center-crop" | "stretch";
    pad?: number;
    mean: number[];
    std: number[];
  };
}

export interface Manifest {
  version: number;
  torch: string;
  models: ModelInfo[];
}

export interface Detection {
  box: [number, number, number, number]; // x1, y1, x2, y2 in source pixels
  score: number;
  class: number;
  label: string;
}

export interface Prediction {
  class: number;
  label: string;
  prob: number;
}

export interface ClassArea {
  class: number;
  label: string;
  share: number; // 0..1 of the image
}

export interface Timings {
  load?: number; // model download + session creation, first run only
  preprocess: number;
  inference: number;
  postprocess: number;
}

interface Common {
  modelId: string;
  backend: Backend;
  timings: Timings;
  image: { width: number; height: number };
}

export type AnalysisResult =
  | (Common & { task: "detection"; detections: Detection[] })
  | (Common & { task: "classification"; predictions: Prediction[] })
  | (Common & {
      task: "segmentation";
      areas: ClassArea[];
      mask: { width: number; height: number; data: Uint8Array };
    });

export interface BenchmarkResult {
  modelId: string;
  backend: Backend;
  runs: number[]; // inference only, ms
  median: number;
  p90: number;
  min: number;
  sessionMs: number;
  threads: number;
}
