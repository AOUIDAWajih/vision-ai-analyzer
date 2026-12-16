import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

// Results computed by ONNX Runtime in Python (ml/evaluation/make_reference.py)
// on the same images: the browser must reproduce them.
const reference = JSON.parse(readFileSync("tests/fixtures/reference.json", "utf8"));
const SAMPLES = Object.keys(reference.images);

type Box = [number, number, number, number];
const iou = (a: Box, b: Box) => {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
};

/** Wait for the analysis of `sample` to finish, then read the exported JSON. */
async function exported(page: Page, sample?: string) {
  if (sample) await page.getByTestId(`sample-${sample}`).click();
  const button = page.getByTestId("export-json");
  await expect(button).toBeVisible();
  const [download] = await Promise.all([page.waitForEvent("download"), button.click()]);
  const data = JSON.parse(readFileSync((await download.path())!, "utf8"));
  if (sample) expect(data.image.name).toBe(sample);
  return data;
}

test.describe("privacy and runtime", () => {
  test("no request leaves the site, and nothing is uploaded", async ({ page }) => {
    const requests: { url: string; method: string }[] = [];
    page.on("request", (r) => requests.push({ url: r.url(), method: r.method() }));
    await page.goto("/detection/");
    await exported(page);
    const origin = new URL(page.url()).origin;
    const external = requests.filter((r) => !r.url.startsWith(origin) && !r.url.startsWith("blob:") && !r.url.startsWith("data:"));
    expect(external).toEqual([]);
    // Only reads (GET, and HEAD for link prefetching): no request ever carries data out.
    expect(requests.filter((r) => r.method !== "GET" && r.method !== "HEAD")).toEqual([]);
  });

  test("page is cross-origin isolated, so WASM can use several threads", async ({ page }) => {
    await page.goto("/benchmark/");
    expect(await page.evaluate(() => self.crossOriginIsolated)).toBe(true);
    await expect(page.getByTestId("env")).toContainText("true");
  });
});

test.describe("browser results match ONNX Runtime in Python", () => {
  test("detection (YOLOv8n)", async ({ page }) => {
    await page.goto("/detection/");
    for (const sample of SAMPLES) {
      const data = await exported(page, sample);
      const got = data.results[0].detections as { box: Box; score: number; class: number }[];
      const want = reference.images[sample].yolov8n as { box: Box; score: number; class: number }[];
      // Resizing differs slightly (canvas vs Pillow): allow boxes near the 0.25 threshold to flip.
      expect(Math.abs(got.length - want.length), `${sample}: ${got.length} vs ${want.length}`).toBeLessThanOrEqual(2);
      for (const w of want.filter((d) => d.score >= 0.4)) {
        const best = Math.max(0, ...got.filter((g) => g.class === w.class).map((g) => iou(g.box, w.box)));
        expect(best, `${sample}: class ${w.class} score ${w.score}`).toBeGreaterThan(0.85);
      }
    }
  });

  test("classification (MobileNetV3 Small and Large)", async ({ page }) => {
    await page.goto("/classification/");
    for (const sample of SAMPLES) {
      const data = await exported(page, sample);
      for (const r of data.results) {
        const want = reference.images[sample][r.model] as { class: number; prob: number }[];
        const got = r.top5 as { class: number; prob: number }[];
        expect(got[0].class, `${sample} ${r.model} top-1`).toBe(want[0].class);
        expect(Math.abs(got[0].prob - want[0].prob)).toBeLessThan(0.08);
        const overlap = got.filter((g) => want.some((w) => w.class === g.class)).length;
        expect(overlap, `${sample} ${r.model} top-5 overlap`).toBeGreaterThanOrEqual(4);
      }
    }
  });

  test("segmentation (LR-ASPP)", async ({ page }) => {
    await page.goto("/segmentation/");
    for (const sample of SAMPLES) {
      const data = await exported(page, sample);
      const got = Object.fromEntries((data.results[0].areas as { class: number; share: number }[]).map((a) => [a.class, a.share]));
      const want = reference.images[sample]["lraspp-mobilenetv3"] as Record<string, number>;
      for (const [cls, share] of Object.entries(want)) {
        if (share < 0.01) continue;
        expect(Math.abs((got[Number(cls)] ?? 0) - share), `${sample} class ${cls}`).toBeLessThan(0.015);
      }
    }
  });
});

test("benchmark produces a timing table", async ({ page }) => {
  await page.goto("/benchmark/");
  await page.getByTestId("runs-select").selectOption("5");
  await page.getByTestId("run-benchmark").click();
  await expect(page.getByTestId("benchmark-table").locator("tbody tr")).toHaveCount(4, { timeout: 110_000 });
});

test("an imported file is analysed", async ({ page }) => {
  await page.goto("/detection/");
  await page.getByTestId("file-input").setInputFiles("public/samples/dogs.jpg");
  const data = await exported(page);
  expect(data.image.name).toBe("dogs.jpg");
  const classes = new Set(data.results[0].detections.map((d: { class: number }) => d.class));
  expect(classes.has(16)).toBe(true); // dog
  test.info().annotations.push({ type: "backend", description: data.results[0].backend });
});

test("WebGPU gives the same predictions as Python @webgpu", async ({ page }) => {
  await page.goto("/classification/");
  await page.getByTestId("backend-select").selectOption("webgpu");
  const data = await exported(page, "cat.jpg");
  for (const r of data.results) {
    expect(r.backend).toBe("webgpu");
    expect(r.top5[0].class).toBe(reference.images["cat.jpg"][r.model][0].class);
  }
});
