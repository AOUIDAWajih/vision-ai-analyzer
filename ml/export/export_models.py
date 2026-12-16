"""Export the pretrained vision models to ONNX and write the browser manifest.

Run inside the ML container (see README):
    python export/export_models.py --out ../web/public/models

For every model the script writes:
  <id>.onnx            the network, fixed input shape, opset 17
  labels/<id>.json     class names, in output order
  manifest.json        everything the browser needs (input size, normalisation,
                       file hash, licence, documented accuracy with its source)

Documented accuracy figures are copied from the weight metadata published by
torchvision / Ultralytics. They are NOT measured by this project; the manifest
says so and links the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import onnx
import torch
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)

OPSET = 17
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TORCHVISION_DOCS = "https://docs.pytorch.org/vision/stable/models.html"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SegOut(torch.nn.Module):
    """torchvision segmentation models return a dict; ONNX wants a tensor."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["out"]


def export_torch(model: torch.nn.Module, path: Path, size: tuple[int, int]) -> None:
    model.eval()
    dummy = torch.zeros(1, 3, size[0], size[1])
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["images"],
        output_names=["output"],
        opset_version=OPSET,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path)))


def torchvision_metrics(weights) -> list[dict]:
    out = []
    for dataset, values in weights.meta["_metrics"].items():
        for name, value in values.items():
            out.append({"dataset": dataset, "name": name, "value": value, "source": TORCHVISION_DOCS})
    return out


def export_classifiers(out: Path) -> list[dict]:
    entries = []
    for model_id, name, builder, weights in [
        ("mobilenetv3-small", "MobileNetV3 Small", mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1),
        ("mobilenetv3-large", "MobileNetV3 Large", mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    ]:
        model = builder(weights=weights)
        path = out / f"{model_id}.onnx"
        export_torch(model, path, (224, 224))
        (out / "labels" / f"{model_id}.json").write_text(json.dumps(weights.meta["categories"]))
        entries.append(
            {
                "id": model_id,
                "task": "classification",
                "name": name,
                "weights": str(weights),
                "dataset": "ImageNet-1K",
                "params": weights.meta["num_params"],
                "gflops": weights.meta.get("_ops"),
                "input": {
                    "width": 224,
                    "height": 224,
                    "resize": "shorter-side-256-center-crop",
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                },
                "metrics": torchvision_metrics(weights),
                "license": "BSD-3-Clause (torchvision)",
                "source": TORCHVISION_DOCS,
            }
        )
    return entries


def export_segmenter(out: Path) -> dict:
    weights = LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    model = SegOut(lraspp_mobilenet_v3_large(weights=weights))
    model_id = "lraspp-mobilenetv3"
    export_torch(model, out / f"{model_id}.onnx", (512, 512))
    (out / "labels" / f"{model_id}.json").write_text(json.dumps(weights.meta["categories"]))
    return {
        "id": model_id,
        "task": "segmentation",
        "name": "LR-ASPP MobileNetV3 Large",
        "weights": str(weights),
        "dataset": "COCO (Pascal VOC classes)",
        "params": weights.meta["num_params"],
        "gflops": weights.meta.get("_ops"),
        "input": {"width": 512, "height": 512, "resize": "stretch", "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "metrics": torchvision_metrics(weights),
        "license": "BSD-3-Clause (torchvision)",
        "source": TORCHVISION_DOCS,
    }


def export_detector(out: Path, work: Path) -> dict:
    from ultralytics import YOLO

    model_id = "yolov8n"
    yolo = YOLO(str(work / "yolov8n.pt"))  # downloaded on first use
    exported = Path(yolo.export(format="onnx", imgsz=640, opset=OPSET, simplify=True, dynamic=False, nms=False))
    shutil.copy(exported, out / f"{model_id}.onnx")
    names = [yolo.names[i] for i in range(len(yolo.names))]
    (out / "labels" / f"{model_id}.json").write_text(json.dumps(names))
    params = sum(p.numel() for p in yolo.model.parameters())
    return {
        "id": model_id,
        "task": "detection",
        "name": "YOLOv8n",
        "weights": "yolov8n.pt (Ultralytics)",
        "dataset": "COCO",
        "params": params,
        "gflops": 8.7,
        "input": {"width": 640, "height": 640, "resize": "letterbox", "pad": 114, "mean": [0, 0, 0], "std": [1, 1, 1]},
        "output": "[1, 84, 8400] = 4 box coords (cx, cy, w, h) + 80 class scores per anchor",
        "metrics": [
            {
                "dataset": "COCO val2017",
                "name": "mAP50-95",
                "value": 37.3,
                "source": "https://docs.ultralytics.com/models/yolov8/",
            }
        ],
        "license": "AGPL-3.0 (Ultralytics)",
        "source": "https://docs.ultralytics.com/models/yolov8/",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/vision-export"))
    args = parser.parse_args()
    out: Path = args.out
    (out / "labels").mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)

    entries = [export_detector(out, args.work), *export_classifiers(out), export_segmenter(out)]
    for entry in entries:
        path = out / f"{entry['id']}.onnx"
        entry["file"] = path.name
        entry["labels"] = f"labels/{entry['id']}.json"
        entry["sizeBytes"] = path.stat().st_size
        entry["sha256"] = sha256(path)
        entry["opset"] = OPSET
        print(f"{entry['id']:<20} {entry['sizeBytes'] / 1e6:6.1f} MB  {entry['sha256'][:12]}")

    manifest = {"version": 1, "torch": torch.__version__, "models": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
