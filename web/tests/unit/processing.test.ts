import { describe, expect, it } from "vitest";
import {
  centerCropBox,
  decodeYolo,
  iou,
  letterboxGeometry,
  median,
  nms,
  percentile,
  rgbaToChw,
  segmentationMap,
  softmax,
  topK,
} from "../../src/lib/vision/processing";

// Same cases as ml/tests/test_processing.py: both implementations must agree.

describe("letterbox", () => {
  it("pads top and bottom of a landscape image", () => {
    expect(letterboxGeometry(1280, 720, 640)).toEqual({ scale: 0.5, padX: 0, padY: 140, width: 640, height: 360 });
  });
  it("rounds half up and floors the padding (odd sizes)", () => {
    const g = letterboxGeometry(1280, 721, 640); // 360.5 -> 361, padding (640 - 361) / 2 -> 139
    expect(g.height).toBe(361);
    expect(g.padY).toBe(139);
  });
});

describe("center crop", () => {
  it("matches torchvision Resize(256) + CenterCrop(224)", () => {
    expect(centerCropBox(1024, 512)).toEqual({ x: 288, y: 32, w: 448, h: 448 });
  });
});

describe("rgbaToChw", () => {
  it("drops alpha, goes channel-major and normalises", () => {
    const rgba = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255]);
    const out = rgbaToChw(rgba, 2, 1, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
    expect(Array.from(out)).toEqual([1, -1, -1, 1, -1, -1]);
  });
});

describe("softmax / topK", () => {
  it("sums to one and is sorted", () => {
    const p = softmax([1, 3, 2]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
    expect(topK([1, 3, 2], 2).map((x) => x.class)).toEqual([1, 2]);
  });
  it("is stable with large logits", () => {
    expect(topK([1000, 1001], 1)[0].prob).toBeCloseTo(0.7311, 4);
  });
});

/** rows: [cx, cy, w, h, class, score] -> channel-major [1, 84, N] */
function yoloOutput(rows: number[][]) {
  const n = rows.length;
  const data = new Float32Array(84 * n);
  rows.forEach(([cx, cy, w, h, c, s], i) => {
    data[i] = cx;
    data[n + i] = cy;
    data[2 * n + i] = w;
    data[3 * n + i] = h;
    data[(4 + c) * n + i] = s;
  });
  return { data, dims: [1, 84, n] };
}

describe("YOLO decoding", () => {
  it("removes overlapping boxes of the same class only", () => {
    const { data, dims } = yoloOutput([
      [100, 100, 50, 50, 0, 0.9],
      [102, 101, 50, 50, 0, 0.8],
      [102, 101, 50, 50, 2, 0.7],
      [400, 400, 40, 40, 0, 0.1],
    ]);
    const out = decodeYolo(data, dims, letterboxGeometry(640, 640, 640), 640, 640);
    expect(out.map((d) => [d.class, Math.round(d.score * 10) / 10])).toEqual([
      [0, 0.9],
      [2, 0.7],
    ]);
  });
  it("maps boxes back to source pixels", () => {
    const { data, dims } = yoloOutput([[320, 320, 100, 100, 0, 0.9]]);
    const [d] = decodeYolo(data, dims, letterboxGeometry(1280, 720, 640), 1280, 720);
    expect(d.box).toEqual([540, 260, 740, 460]);
  });
  it("filtering after NMS equals NMS after filtering", () => {
    const rnd = mulberry32(7);
    const cands = Array.from({ length: 300 }, () => {
      const x = rnd() * 600;
      const y = rnd() * 600;
      return { box: [x, y, x + 20 + rnd() * 80, y + 20 + rnd() * 80] as [number, number, number, number], score: rnd(), class: Math.floor(rnd() * 3) };
    });
    for (const thr of [0.25, 0.5, 0.8]) {
      const a = nms(cands, 0.7).filter((d) => d.score >= thr);
      const b = nms(cands.filter((d) => d.score >= thr), 0.7);
      expect(a).toEqual(b);
    }
  });
});

describe("iou", () => {
  it("is 1 for identical boxes and 0 for disjoint ones", () => {
    expect(iou([0, 0, 10, 10], [0, 0, 10, 10])).toBe(1);
    expect(iou([0, 0, 10, 10], [20, 20, 30, 30])).toBe(0);
    expect(iou([0, 0, 10, 10], [5, 0, 15, 10])).toBeCloseTo(1 / 3);
  });
});

describe("segmentation", () => {
  it("computes argmax map and shares", () => {
    const [C, H, W] = [3, 4, 4];
    const data = new Float32Array(C * H * W);
    for (let i = 0; i < 8; i++) data[1 * H * W + i] = 5; // top half -> class 1
    const seg = segmentationMap(data, [1, C, H, W]);
    expect(seg.areas).toEqual([
      { class: 0, share: 0.5 },
      { class: 1, share: 0.5 },
    ]);
    expect(seg.map[0]).toBe(1);
    expect(seg.map[15]).toBe(0);
  });
});

describe("stats", () => {
  it("median and p90", () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 2, 3])).toBe(2.5);
    expect(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90)).toBe(9);
  });
});

function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
