"""Run every model with ONNX Runtime (CPU, Python) on the sample images.

The output, web/tests/fixtures/reference.json, is what the browser must
reproduce: the Playwright test compares its own results with these.

    python evaluation/make_reference.py --models ../web/public/models \
        --images ../web/public/samples --out ../web/tests/fixtures/reference.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision_ref import processing as P  # noqa: E402


def run(models_dir: Path, images_dir: Path) -> dict:
    manifest = json.loads((models_dir / "manifest.json").read_text())
    results: dict = {"onnxruntime": ort.__version__, "images": {}}
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    for m in manifest["models"]:
        session = ort.InferenceSession(str(models_dir / m["file"]), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        inp = m["input"]
        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            entry = results["images"].setdefault(img_path.name, {"width": img.width, "height": img.height})
            if m["task"] == "detection":
                x, g = P.preprocess_letterbox(img, inp["width"], inp.get("pad", 114))
                out = session.run(None, {name: x})[0]
                entry[m["id"]] = [
                    {"box": [round(v, 2) for v in b[:4]], "score": round(b[4], 4), "class": b[5]}
                    for b in P.decode_yolo(out, g, img.width, img.height)
                ]
            elif m["task"] == "classification":
                x = P.preprocess_classification(img, inp["width"], inp["mean"], inp["std"])
                out = session.run(None, {name: x})[0][0]
                entry[m["id"]] = [{"class": c, "prob": round(p, 5)} for c, p in P.topk(out, 5)]
            elif m["task"] == "segmentation":
                x = P.preprocess_stretch(img, inp["width"], inp["height"], inp["mean"], inp["std"])
                out = session.run(None, {name: x})[0]
                entry[m["id"]] = {str(c): round(a, 5) for c, a in P.segmentation_areas(out).items()}
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(args.models, args.images), indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
