import numpy as np
import pytest
from PIL import Image

from vision_ref import processing as P


def test_letterbox_landscape_pads_top_and_bottom():
    g = P.letterbox_geometry(1280, 720, 640)
    assert g.scale == pytest.approx(0.5)
    assert (g.width, g.height) == (640, 360)
    assert (g.pad_x, g.pad_y) == (0, 140)


def test_letterbox_tensor_shape_and_padding_value():
    x, _ = P.preprocess_letterbox(Image.new("RGB", (100, 50), (255, 0, 0)), 64)
    assert x.shape == (1, 3, 64, 64)
    assert x[0, 0, 0, 0] == pytest.approx(114 / 255)  # padded row
    assert x[0, 0, 32, 32] == pytest.approx(1.0)  # red channel inside the image


def test_center_crop_matches_torchvision_geometry():
    # 1024x512: shorter side 512 -> 256 (scale 0.5), so the 224 crop covers 448 source pixels
    x, y, w, h = P.center_crop_box(1024, 512)
    assert (w, h) == pytest.approx((448, 448))
    assert (x, y) == pytest.approx((288, 32))


def test_topk_is_sorted_softmax():
    out = P.topk(np.array([1.0, 3.0, 2.0]), 2)
    assert [c for c, _ in out] == [1, 2]
    assert sum(p for _, p in P.topk(np.array([1.0, 3.0, 2.0]), 3)) == pytest.approx(1.0)


def _yolo_output(rows):
    """rows: (cx, cy, w, h, class, score) -> [1, 84, N]"""
    out = np.zeros((1, 84, len(rows)), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(rows):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + c, i] = s
    return out


def test_yolo_nms_removes_overlap_same_class_only():
    g = P.letterbox_geometry(640, 640, 640)
    out = _yolo_output(
        [
            (100, 100, 50, 50, 0, 0.9),
            (102, 101, 50, 50, 0, 0.8),  # duplicate person -> removed
            (102, 101, 50, 50, 2, 0.7),  # same place, other class -> kept
            (400, 400, 40, 40, 0, 0.1),  # below threshold
        ]
    )
    boxes = P.decode_yolo(out, g, 640, 640)
    assert [(b[5], round(b[4], 1)) for b in boxes] == [(0, 0.9), (2, 0.7)]


def test_yolo_boxes_are_mapped_back_to_source_pixels():
    g = P.letterbox_geometry(1280, 720, 640)  # scale 0.5, pad_y 140
    out = _yolo_output([(320, 320, 100, 100, 0, 0.9)])
    (x1, y1, x2, y2, _, _), = P.decode_yolo(out, g, 1280, 720)
    assert (x1, y1, x2, y2) == pytest.approx((540, 260, 740, 460))


def test_segmentation_areas_sum_to_one():
    logits = np.zeros((1, 3, 4, 4), np.float32)
    logits[0, 1, :2] = 5  # top half -> class 1
    areas = P.segmentation_areas(logits)
    assert areas == {0: 0.5, 1: 0.5}
