import type { AnalysisResult, BackendChoice, BenchmarkResult, ModelInfo } from "./types";

export interface RuntimeEnv {
  webgpu: boolean;
  crossOriginIsolated: boolean;
  threads: number;
  ortVersion: string;
  cores: number;
}

export interface AnalyzeOptions {
  confidence: number;
  iou: number;
}

export type WorkerRequest =
  | { type: "env"; id: number }
  | {
      type: "analyze";
      id: number;
      model: ModelInfo;
      backend: BackendChoice;
      bitmap: ImageBitmap;
      options: AnalyzeOptions;
    }
  | {
      type: "benchmark";
      id: number;
      model: ModelInfo;
      backend: BackendChoice;
      bitmap: ImageBitmap;
      warmup: number;
      runs: number;
    };

export type WorkerResponse =
  | { type: "progress"; id: number; modelId: string; loaded: number; total: number; phase?: "download" | "run" }
  | { type: "result"; id: number; result: AnalysisResult }
  | { type: "benchmark"; id: number; result: BenchmarkResult }
  | { type: "env"; id: number; env: RuntimeEnv }
  | { type: "error"; id: number; message: string };
