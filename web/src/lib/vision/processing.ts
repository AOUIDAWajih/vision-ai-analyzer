// Pure pre/post-processing, no DOM and no ONNX Runtime: unit-tested with Vitest
// and mirrored line by line by ml/vision_ref/processing.py.

export interface Letterbox {
  scale: number;
  padX: number;
  padY: number;
  width: number;
  height: number;
}

export function letterboxGeometry(srcW: number, srcH: number, size: number): Letterbox {
  // Same rounding as the Python reference: half up for the size, floor for the padding.
  const scale = Math.min(size / srcW, size / srcH);
  const width = Math.floor(srcW * scale + 0.5);
  const height = Math.floor(srcH * scale + 0.5);
  return {
    scale,
    padX: Math.floor((size - width) / 2),
    padY: Math.floor((size - height) / 2),
    width,
    height,
  };
}

/** Source rectangle kept by torchvision Resize(256) + CenterCrop(crop). */
export function centerCropBox(srcW: number, srcH: number, resize = 256, crop = 224) {
  const scale = resize / Math.min(srcW, srcH);
  const side = crop / scale;
  return { x: (srcW - side) / 2, y: (srcH - side) / 2, w: side, h: side };
}

/** RGBA pixels (canvas ImageData layout) -> NCHW float32, /255 then (x - mean) / std. */
export function rgbaToChw(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  mean: number[] = [0, 0, 0],
  std: number[] = [1, 1, 1],
): Float32Array {
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * plane + i] = (rgba[i * 4 + c] / 255 - mean[c]) / std[c];
    }
  }
  return out;
}

export function softmax(logits: ArrayLike<number>): Float64Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]);
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += out[i] = Math.exp(logits[i] - max);
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export function topK(logits: ArrayLike<number>, k = 5): { class: number; prob: number }[] {
  const p = softmax(logits);
  return Array.from(p, (prob, cls) => ({ class: cls, prob }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, k);
}

export type Box = [number, number, number, number];

export function iou(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

export interface RawDetection {
  box: Box;
  score: number;
  class: number;
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/**
 * YOLOv8 head [1, 4 + C, N] (channel-major) -> detections in source pixels.
 * Undo the letterbox, keep score >= conf, then class-wise NMS (Ultralytics
 * defaults: conf 0.25, IoU 0.7).
 */
export function decodeYolo(
  data: Float32Array,
  dims: readonly number[],
  g: Letterbox,
  srcW: number,
  srcH: number,
  conf = 0.25,
  iouThr = 0.7,
): RawDetection[] {
  const [, channels, n] = dims;
  const classes = channels - 4;
  const candidates: RawDetection[] = [];
  for (let i = 0; i < n; i++) {
    let best = -1;
    let score = -Infinity;
    for (let c = 0; c < classes; c++) {
      const s = data[(4 + c) * n + i];
      if (s > score) {
        score = s;
        best = c;
      }
    }
    if (score < conf) continue;
    const cx = data[i];
    const cy = data[n + i];
    const w = data[2 * n + i];
    const h = data[3 * n + i];
    candidates.push({
      box: [
        clamp((cx - w / 2 - g.padX) / g.scale, 0, srcW),
        clamp((cy - h / 2 - g.padY) / g.scale, 0, srcH),
        clamp((cx + w / 2 - g.padX) / g.scale, 0, srcW),
        clamp((cy + h / 2 - g.padY) / g.scale, 0, srcH),
      ],
      score,
      class: best,
    });
  }
  return nms(candidates, iouThr);
}

export function nms(candidates: RawDetection[], iouThr: number): RawDetection[] {
  const sorted = [...candidates].sort((a, b) => b.score - a.score);
  const kept: RawDetection[] = [];
  for (const d of sorted) {
    if (kept.every((k) => k.class !== d.class || iou(k.box, d.box) <= iouThr)) kept.push(d);
  }
  return kept;
}

/** Logits [1, C, H, W] -> per-pixel argmax class map and share of pixels per class. */
export function segmentationMap(data: Float32Array, dims: readonly number[]) {
  const [, classes, h, w] = dims;
  const plane = h * w;
  const map = new Uint8Array(plane);
  const counts = new Array<number>(classes).fill(0);
  for (let i = 0; i < plane; i++) {
    let best = 0;
    let v = data[i];
    for (let c = 1; c < classes; c++) {
      const x = data[c * plane + i];
      if (x > v) {
        v = x;
        best = c;
      }
    }
    map[i] = best;
    counts[best]++;
  }
  const areas = counts
    .map((n, cls) => ({ class: cls, share: n / plane }))
    .filter((a) => a.share > 0)
    .sort((a, b) => b.share - a.share);
  return { map, width: w, height: h, areas };
}

export function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function percentile(values: number[], p: number): number {
  const s = [...values].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1));
  return s[idx];
}
