"""Checks on the exported .onnx files (skipped when they are not present).

- every file matches the hash and input size written in the manifest;
- ONNX Runtime returns the expected output shapes;
- with PyTorch installed (local container, not CI), ONNX and PyTorch agree.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

MODELS = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parents[2] / "web/public/models"))
manifest_path = MODELS / "manifest.json"
pytestmark = pytest.mark.skipif(not manifest_path.exists(), reason="models not exported/downloaded")
MANIFEST = json.loads(manifest_path.read_text())["models"] if manifest_path.exists() else []
EXPECTED_OUTPUT = {
    "detection": lambda m: (1, 84, 8400),
    "classification": lambda m: (1, 1000),
    "segmentation": lambda m: (1, 21, m["input"]["height"], m["input"]["width"]),
}


def _input(m, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((1, 3, m["input"]["height"], m["input"]["width"]), dtype=np.float32)


@pytest.mark.parametrize("m", MANIFEST, ids=lambda m: m["id"])
def test_file_matches_manifest(m):
    data = (MODELS / m["file"]).read_bytes()
    assert len(data) == m["sizeBytes"]
    assert hashlib.sha256(data).hexdigest() == m["sha256"]
    labels = json.loads((MODELS / m["labels"]).read_text())
    assert len(labels) == EXPECTED_OUTPUT[m["task"]](m)[1] - (4 if m["task"] == "detection" else 0)


@pytest.mark.parametrize("m", MANIFEST, ids=lambda m: m["id"])
def test_onnx_output_shape(m):
    s = ort.InferenceSession(str(MODELS / m["file"]), providers=["CPUExecutionProvider"])
    (out,) = s.run(None, {s.get_inputs()[0].name: _input(m)})
    assert out.shape == EXPECTED_OUTPUT[m["task"]](m)
    assert np.isfinite(out).all()


@pytest.mark.parametrize("m", [m for m in MANIFEST if m["task"] != "detection"], ids=lambda m: m["id"])
def test_onnx_matches_pytorch(m):
    torch = pytest.importorskip("torch")
    import torchvision.models as tvm
    import torchvision.models.segmentation as tvs

    builders = {
        "mobilenetv3-small": lambda: tvm.mobilenet_v3_small(weights="IMAGENET1K_V1"),
        "mobilenetv3-large": lambda: tvm.mobilenet_v3_large(weights="IMAGENET1K_V2"),
        "lraspp-mobilenetv3": lambda: tvs.lraspp_mobilenet_v3_large(weights="COCO_WITH_VOC_LABELS_V1"),
    }
    model = builders[m["id"]]().eval()
    x = _input(m, seed=1)
    with torch.no_grad():
        ref = model(torch.from_numpy(x))
    ref = (ref["out"] if isinstance(ref, dict) else ref).numpy()
    s = ort.InferenceSession(str(MODELS / m["file"]), providers=["CPUExecutionProvider"])
    (out,) = s.run(None, {s.get_inputs()[0].name: x})
    assert np.abs(out - ref).max() < 1e-3
    assert (out.reshape(out.shape[0], out.shape[1], -1).argmax(1) == ref.reshape(ref.shape[0], ref.shape[1], -1).argmax(1)).mean() > 0.999


def test_yolo_onnx_matches_ultralytics():
    m = next((m for m in MANIFEST if m["task"] == "detection"), None)
    if m is None:
        pytest.skip("no detector")
    pytest.importorskip("torch")
    ultralytics = pytest.importorskip("ultralytics")
    weights = Path("/tmp/vision-export/yolov8n.pt")
    if not weights.exists():
        pytest.skip("yolov8n.pt not downloaded")
    import torch

    net = ultralytics.YOLO(str(weights)).model.eval()
    x = _input(m, seed=2)
    with torch.no_grad():
        ref = net(torch.from_numpy(x))[0].numpy()
    s = ort.InferenceSession(str(MODELS / m["file"]), providers=["CPUExecutionProvider"])
    (out,) = s.run(None, {s.get_inputs()[0].name: x})
    assert np.abs(out - ref).max() < 1e-2  # box coords are in pixels (0..640)
