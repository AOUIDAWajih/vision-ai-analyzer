# Vision AI Analyzer

**Computer vision that runs in your browser.** Object detection, semantic segmentation and image classification with deep learning models executed on the visitor's own device through ONNX Runtime Web (WebGPU, with a WebAssembly fallback). There is no backend: the site is static files, and images never leave the page.

**Live demo:** https://aouidawajih-vision-ai.vercel.app

![Object detection](docs/screenshots/detection.png)

| Segmentation | Classification |
| --- | --- |
| ![Segmentation](docs/screenshots/segmentation.png) | ![Classification](docs/screenshots/classification.png) |

## What it does

| Module | Model | Output |
| --- | --- | --- |
| 01 Object detection | YOLOv8n (COCO, 80 classes) | Boxes, classes, scores, adjustable threshold, JSON export |
| 02 Segmentation | LR-ASPP MobileNetV3 Large (Pascal VOC classes) | Per-pixel class mask over the photo, area per class |
| 03 Classification | MobileNetV3 Small and Large (ImageNet-1K) | Top-5 of both models side by side |
| 04 Anomaly detection | PatchCore on MVTec AD | *Planned for V2, not built yet* |
| 05 Benchmark | All of the above | Median / p90 latency per model and engine on the visitor's device |

Every result shows the engine that really ran (WebGPU or WASM), the inference time, and the first-load time (download + session creation).

## How it works

```mermaid
flowchart LR
  subgraph Offline["ml/ (Python, Docker, not deployed)"]
    A[PyTorch weights<br/>torchvision, Ultralytics] --> B[ONNX export<br/>opset 17, fixed shapes]
    B --> C[Checks<br/>ONNX vs PyTorch<br/>reference results]
  end
  B -->|GitHub Release + SHA-256| D[Static site<br/>Next.js export on Vercel]
  subgraph Browser["Visitor's browser"]
    D --> E[Page<br/>React, canvas overlays]
    E <-->|ImageBitmap / results| F[Web Worker<br/>ONNX Runtime Web]
    F --> G{WebGPU?}
    G -->|yes| H[GPU]
    G -->|no| I[WASM SIMD<br/>multi-threaded]
    F <--> J[(Cache API<br/>model files)]
  end
```

- **Inference in a Web Worker.** The page sends an `ImageBitmap`; the worker resizes it on an `OffscreenCanvas`, builds the tensor, runs the session and post-processes. The UI never freezes. Jobs run one at a time (ONNX Runtime cannot create two WebGPU sessions concurrently).
- **WebGPU first, WASM fallback.** `auto` asks for a WebGPU adapter and falls back to WASM if there is none or if session creation fails. The site is served with `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy`, so the page is cross-origin isolated and WASM can use several threads.
- **Self-hosted runtime.** ONNX Runtime Web and its `.wasm` files are served from the site itself (`/ort/`), loaded outside the bundler. With the CSP `connect-src 'self'`, the page cannot send data anywhere else.
- **Models.** The `.onnx` files are kept out of git, published as a GitHub Release and downloaded at build time. `fetch-models.mjs` checks each file against the SHA-256 recorded in the committed `manifest.json`. In the browser they are cached with the Cache API, keyed by hash.
- **Pre/post-processing written twice, on purpose.** `web/src/lib/vision/processing.ts` (letterbox, centre crop, normalisation, YOLO decoding with class-wise NMS, softmax, argmax and areas) is mirrored by `ml/vision_ref/processing.py`, and both have the same unit tests.

## Proof that the browser gets it right

Showing boxes is easy; showing they are the *right* boxes is the point. The tests check three levels:

1. **PyTorch → ONNX** (`ml/tests/test_models.py`, local container with PyTorch): on random inputs, the ONNX outputs of the three torchvision models match PyTorch within 1e-3, with the same argmax on more than 99.9% of positions. YOLOv8n matches the Ultralytics model within 1e-2 pixel units.
2. **Reference results** (`ml/evaluation/make_reference.py`): ONNX Runtime in Python runs every model on the 4 sample images, with the NumPy pre/post-processing, and writes `web/tests/fixtures/reference.json`.
3. **Browser = Python** (`web/tests/e2e/app.spec.ts`, Playwright on the production build): the site analyses the same images in Chromium and its exported JSON must match the reference:
   - detection: every reference box with a score of at least 0.4 has a box of the same class with IoU > 0.85, and the counts differ by at most 2 (canvas and Pillow resize slightly differently, so boxes close to the 0.25 threshold can flip);
   - classification: same top-1 for both models, probability within 0.08, at least 4 of the top-5 shared;
   - segmentation: class areas within 1.5 percentage points.

   The same check runs a second time on **WebGPU** (SwiftShader, software GPU) for classification. There is also a privacy test: every request stays on the site's origin and nothing but GET/HEAD is ever sent.

| Suite | Tests | Where |
| --- | --- | --- |
| Pytest (processing + ONNX files + PyTorch parity) | 19 | local Docker; CI without PyTorch (parity tests skipped there) |
| Vitest (processing) | 12 | local + CI |
| Playwright (WASM + WebGPU) | 8 | local Docker + CI |

## Measured speed

The **Benchmark** page measures each model live on the visitor's device: same image, fixed input size, 3 warm-up runs, then the median of N timed runs of `session.run` plus the read-back of the output (pre/post-processing excluded).

One run, for scale only: headless Chromium 160 in Docker on an Intel Core i5-8365U laptop (4 cores / 8 threads), **WASM, 4 threads**, 10 timed runs, no GPU:

| Model | Input | ONNX size | Median | p90 |
| --- | --- | --- | --- | --- |
| YOLOv8n | 640×640 | 12.8 MB | 404 ms | 437 ms |
| MobileNetV3 Small | 224×224 | 10.2 MB | 20.8 ms | 25.6 ms |
| MobileNetV3 Large | 224×224 | 21.9 MB | 40.5 ms | 44.5 ms |
| LR-ASPP MobileNetV3 | 512×512 | 12.9 MB | 270 ms | 287 ms |

These numbers depend on the device, browser and engine: compare them only with the same setup. WebGPU numbers on a real GPU are not reported here yet.

## Models and accuracy

Accuracy figures are the ones **published with the weights**, not measured by this project; they are stored in `manifest.json` with their source and shown in the UI as "documented".

| Model | Params | Documented accuracy | Licence |
| --- | --- | --- | --- |
| YOLOv8n | 3.2M | mAP50-95 37.3 (COCO val2017) | AGPL-3.0, Ultralytics |
| MobileNetV3 Small (IMAGENET1K_V1) | 2.5M | acc@1 67.668, acc@5 87.402 (ImageNet-1K) | BSD-3-Clause, torchvision |
| MobileNetV3 Large (IMAGENET1K_V2) | 5.5M | acc@1 75.274, acc@5 92.566 (ImageNet-1K) | BSD-3-Clause, torchvision |
| LR-ASPP MobileNetV3 Large | 3.2M | mIoU 57.9, pixel acc 91.2 (COCO val2017, VOC labels) | BSD-3-Clause, torchvision |

Sources: [torchvision models](https://docs.pytorch.org/vision/stable/models.html), [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/).

## Run it locally

Only Docker is needed.

```bash
# site, in development mode: http://localhost:3000
docker compose up -d web

# export the models (PyTorch -> ONNX) into web/public/models, then test them
docker compose run --rm ml python export/export_models.py --out ../web/public/models
docker compose run --rm ml python -m pytest -v
docker compose run --rm ml python evaluation/make_reference.py \
  --models ../web/public/models --images ../web/public/samples --out ../web/tests/fixtures/reference.json

# web checks
docker compose run --rm web sh -c "npm run lint && npm run typecheck && npm test && npm run build"

# browser tests on the production build
docker run --rm --ipc=host -v "$PWD/web:/app" -v vision-ai-analyzer_web_node_modules:/app/node_modules -w /app \
  mcr.microsoft.com/playwright:v1.66.0-noble npx playwright test --project=chromium-wasm --project=chromium-webgpu
```

Without exporting, `npm run models` downloads the published models from the GitHub Release.

## Repository layout

```
ml/                 Python, not deployed
  export/           PyTorch -> ONNX, manifest with hashes and documented metrics
  vision_ref/       NumPy reference pre/post-processing
  evaluation/       reference results on the sample images
  tests/            pytest
web/                Next.js 16 static site
  src/lib/vision/   processing.ts, worker.ts (ONNX Runtime), engine.ts (worker client)
  src/components/   Analyzer, Benchmark, pages
  scripts/          copy ONNX Runtime files, download models
  tests/            unit (Vitest), e2e (Playwright), fixtures
docs/screenshots/
```

## Limitations

- Canvas resizing (browser) and Pillow resizing (Python) are close but not identical: low-confidence detections can differ between the two, which the tests allow for explicitly.
- MobileNetV3 Large uses the torchvision `IMAGENET1K_V2` weights, trained with a recipe that gives lower, better-spread probabilities than V1: its top-1 is often more accurate but less "confident".
- The segmentation model sees the image stretched to 512×512; the mask is stretched back.
- The models are pretrained; no fine-tuning yet.
- WebGPU depends on the browser (Chrome/Edge yes, Firefox and Safari depending on version) and is tested in CI only with a software GPU.
- `performance.measureUserAgentSpecificMemory` (page memory) only exists in Chromium-based browsers; elsewhere memory shows "—".

## Roadmap

- V2: anomaly detection (PatchCore, MVTec AD) with heatmaps.
- Fine-tune one model (for example YOLOv8n on a small custom dataset) and report its mAP / precision / recall measured here.
- FP16 / INT8 quantised variants in the benchmark.
- WebGPU figures on real hardware, demo video.

## Credits and licence

Sample images are CC0: [street](https://stocksnap.io/photo/streets-bus-96EF76D433), [dogs](https://stocksnap.io/photo/dogs-playing-NDBK7KEUR5), [market](https://stocksnap.io/photo/people-market-UG19GNLX5V) (StockSnap), [cat](https://commons.wikimedia.org/w/index.php?curid=131022178) (Wikimedia Commons).

The code is released under the **GNU AGPL-3.0** (see `LICENSE`), because it distributes YOLOv8n weights from Ultralytics, which are AGPL-3.0. torchvision weights are BSD-3-Clause.

Author: Wajih Aouida.
