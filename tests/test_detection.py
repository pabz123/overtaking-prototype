"""Unit tests for vehicle detection wrapper, track table CSV I/O, and video runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from overtake.detection.detector import Detector, map_class_names_to_ids
from overtake.tracking.track_table import COLUMNS, read_csv, rows_from_result, write_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPO_ROOT / "yolo26n.pt"


class _FakeTensor:
    """Minimal stand-in mimicking a PyTorch tensor's .cpu().numpy() interface."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data)

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._data


def _load_run_detection():
    script_path = REPO_ROOT / "scripts" / "run_detection.py"
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rows_from_result_numpy_and_tensor_like() -> None:
    """1. rows_from_result extracts widths, class names, and original-pixel boxes."""
    names = {0: "person", 2: "car", 5: "bus", 7: "truck"}
    boxes = SimpleNamespace(
        xyxy=np.array([[100.0, 200.0, 250.5, 340.0], [1200.0, 410.0, 1480.0, 620.0]]),
        cls=np.array([2.0, 7.0]),
        conf=np.array([0.87, 0.64]),
        id=np.array([11.0, 14.0]),
    )
    fake_result = SimpleNamespace(boxes=boxes, names=names)

    rows = rows_from_result(
        result=fake_result,
        frame_idx=5,
        t_pos_msec=166.7,
        t_fps=5 / 30.0,
        image_w=1920,
        image_h=1080,
    )

    assert len(rows) == 2
    assert tuple(rows[0].keys()) == COLUMNS
    assert rows[0]["frame_idx"] == 5
    assert rows[0]["t_pos_msec"] == pytest.approx(166.7)
    assert rows[0]["t_fps"] == pytest.approx(5 / 30.0)
    assert rows[0]["track_id"] == 11
    assert rows[0]["class_name"] == "car"
    assert rows[0]["conf"] == pytest.approx(0.87)
    assert rows[0]["x1"] == pytest.approx(100.0)
    assert rows[0]["y1"] == pytest.approx(200.0)
    assert rows[0]["x2"] == pytest.approx(250.5)
    assert rows[0]["y2"] == pytest.approx(340.0)
    assert rows[0]["box_width_px"] == pytest.approx(150.5)
    assert rows[0]["box_height_px"] == pytest.approx(140.0)
    assert rows[0]["image_w"] == 1920
    assert rows[0]["image_h"] == 1080

    assert rows[1]["track_id"] == 14
    assert rows[1]["class_name"] == "truck"
    assert rows[1]["box_width_px"] == pytest.approx(280.0)
    assert rows[1]["box_height_px"] == pytest.approx(210.0)

    # Also verify tensor-like inputs supporting .cpu().numpy()
    tensor_boxes = SimpleNamespace(
        xyxy=_FakeTensor(boxes.xyxy),
        cls=_FakeTensor(boxes.cls),
        conf=_FakeTensor(boxes.conf),
        id=_FakeTensor(boxes.id),
    )
    tensor_rows = rows_from_result(
        result=SimpleNamespace(boxes=tensor_boxes, names=names),
        frame_idx=5,
        t_pos_msec=166.7,
        t_fps=5 / 30.0,
        image_w=1920,
        image_h=1080,
    )
    assert tensor_rows == rows


def test_rows_from_result_missing_track_id_and_empty_boxes() -> None:
    """2. boxes.id = None yields track_id None; empty boxes yield []."""
    names = {2: "car"}
    boxes = SimpleNamespace(
        xyxy=np.array([[10.0, 20.0, 60.0, 80.0]]),
        cls=np.array([2]),
        conf=np.array([0.91]),
        id=None,
    )
    rows = rows_from_result(
        result=SimpleNamespace(boxes=boxes, names=names),
        frame_idx=0,
        t_pos_msec=0.0,
        t_fps=0.0,
        image_w=640,
        image_h=480,
    )
    assert len(rows) == 1
    assert rows[0]["track_id"] is None
    assert rows[0]["class_name"] == "car"

    empty_boxes = SimpleNamespace(
        xyxy=np.empty((0, 4)),
        cls=np.empty((0,)),
        conf=np.empty((0,)),
        id=None,
    )
    assert rows_from_result(
        SimpleNamespace(boxes=empty_boxes, names=names), 0, 0.0, 0.0, 640, 480
    ) == []
    assert rows_from_result(
        SimpleNamespace(boxes=None, names=names), 0, 0.0, 0.0, 640, 480
    ) == []


def test_write_and_read_csv_round_trip(tmp_path: Path) -> None:
    """3. write_csv and read_csv round-trip rows including None track_ids and empty tables."""
    rows = [
        {
            "frame_idx": 0,
            "t_pos_msec": 0.0,
            "t_fps": 0.0,
            "track_id": 1,
            "class_name": "bus",
            "conf": 0.88,
            "x1": 12.5,
            "y1": 230.0,
            "x2": 800.25,
            "y2": 750.5,
            "box_width_px": 787.75,
            "box_height_px": 520.5,
            "image_w": 810,
            "image_h": 1080,
        },
        {
            "frame_idx": 1,
            "t_pos_msec": 33.333,
            "t_fps": 1 / 30.0,
            "track_id": None,
            "class_name": "car",
            "conf": 0.42,
            "x1": 300.0,
            "y1": 400.0,
            "x2": 345.0,
            "y2": 430.0,
            "box_width_px": 45.0,
            "box_height_px": 30.0,
            "image_w": 1920,
            "image_h": 1080,
        },
    ]

    csv_path = tmp_path / "tracks.csv"
    write_csv(rows, csv_path)
    loaded = read_csv(csv_path)

    assert len(loaded) == 2
    assert loaded[0]["track_id"] == 1
    assert loaded[1]["track_id"] is None
    for orig, back in zip(rows, loaded):
        assert set(back.keys()) == set(COLUMNS)
        for key in COLUMNS:
            if isinstance(orig[key], float):
                assert back[key] == pytest.approx(orig[key])
            else:
                assert back[key] == orig[key]

    empty_csv = tmp_path / "empty.csv"
    write_csv([], empty_csv)
    assert read_csv(empty_csv) == []


def test_map_class_names_to_ids() -> None:
    """4. Class names map dynamically from model.names without hard-coded IDs."""
    fake_names = {10: "bicycle", 21: "car", 35: "motorcycle", 42: "bus", 99: "truck"}
    ids = map_class_names_to_ids(fake_names, ["car", "motorcycle", "bus", "truck"])
    assert ids == [21, 35, 42, 99]

    # Duplicate requested names are deduplicated while preserving order
    assert map_class_names_to_ids(fake_names, ["bus", "car", "bus"]) == [42, 21]

    # Unknown class name raises ValueError
    with pytest.raises(ValueError, match="minibus"):
        map_class_names_to_ids(fake_names, ["car", "minibus"])

    # Empty class list raises ValueError
    with pytest.raises(ValueError):
        map_class_names_to_ids(fake_names, [])


def test_run_video_detection_with_fake_detector(tmp_path: Path) -> None:
    """run_detection.py processes a synthetic video, writes CSV and annotated MP4."""
    mod = _load_run_detection()
    video_path = tmp_path / "clip.mp4"
    out_csv = tmp_path / "tracks.csv"
    out_mp4 = tmp_path / "annotated.mp4"

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for i in range(4):
        writer.write(np.full((240, 320, 3), i * 30, dtype=np.uint8))
    writer.release()

    class _FakeDetector:
        def __init__(self) -> None:
            self.calls = 0

        def track_frame(self, frame_bgr: np.ndarray) -> SimpleNamespace:
            self.calls += 1
            boxes = SimpleNamespace(
                xyxy=np.array([[20.0 + self.calls, 40.0, 120.0 + self.calls, 140.0]]),
                cls=np.array([2]),
                conf=np.array([0.85]),
                id=np.array([7]),
            )
            return SimpleNamespace(boxes=boxes, names={2: "car"})

    summary = mod.run_video_detection(
        video_path=video_path,
        out_csv=out_csv,
        annotate_path=out_mp4,
        detector=_FakeDetector(),
    )

    assert summary["frames_processed"] == 4
    assert summary["total_rows"] == 4
    assert summary["mean_inference_ms"] >= 0.0
    assert summary["effective_fps"] > 0.0
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    rows = read_csv(out_csv)
    assert len(rows) == 4
    assert [r["frame_idx"] for r in rows] == [0, 1, 2, 3]
    assert rows[0]["t_fps"] == pytest.approx(0.0)
    assert rows[3]["t_fps"] == pytest.approx(0.3)
    assert rows[3]["t_pos_msec"] == pytest.approx(300.0)


@pytest.mark.slow
@pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="yolo26n.pt weights not present")
def test_real_detector_on_single_frame() -> None:
    """5. Real Detector runs on a single frame when yolo26n.pt is present."""
    detector = Detector(model_path=WEIGHTS_PATH, imgsz=640, conf=0.25)
    bus_path = REPO_ROOT / "bus.jpg"
    if bus_path.exists():
        frame = cv2.imread(str(bus_path))
        assert frame is not None
    else:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

    result = detector.track_frame(frame)
    image_h, image_w = frame.shape[:2]
    rows = rows_from_result(
        result=result,
        frame_idx=0,
        t_pos_msec=0.0,
        t_fps=0.0,
        image_w=image_w,
        image_h=image_h,
    )
    for row in rows:
        assert row["class_name"] in {"car", "motorcycle", "bus", "truck"}
        assert 0.0 <= row["x1"] < row["x2"] <= image_w + 1e-3
        assert 0.0 <= row["y1"] < row["y2"] <= image_h + 1e-3
        assert row["box_width_px"] > 0.0
        assert row["box_height_px"] > 0.0
