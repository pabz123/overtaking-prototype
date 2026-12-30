"""Tests for scripts/make_demo_video.py (T6 Part C)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np

from overtake.tracking.track_table import COLUMNS as TRACK_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_COLUMNS = TRACK_COLUMNS + (
    "width_used_m",
    "distance_m",
    "distance_sigma_m",
    "kf_distance_m",
    "kf_distance_sigma_m",
    "closing_speed_mps",
    "closing_speed_sigma_mps",
    "closing_speed_ls_mps",
    "kf_accepted",
)


def _load_demo_script():
    script_path = REPO_ROOT / "scripts" / "make_demo_video.py"
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_demo_video_preserves_frame_count_and_dimensions(tmp_path: Path) -> None:
    """Part C test: synthetic video + enriched CSV -> demo MP4 with matching frame count."""
    mod = _load_demo_script()
    in_video = tmp_path / "input.mp4"
    in_csv = tmp_path / "enriched.csv"
    out_video = tmp_path / "demo.mp4"

    width, height, fps, n_frames = 320, 240, 15.0, 6
    writer = cv2.VideoWriter(str(in_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((height, width, 3), 40 + i * 20, dtype=np.uint8))
    writer.release()

    # Build enriched CSV covering green reliable box, orange high-sigma box,
    # orange missing-speed box with distance_m fallback, and frames with no boxes.
    rows = [
        {
            "frame_idx": 0,
            "t_pos_msec": 0.0,
            "t_fps": 0.0,
            "track_id": 1,
            "class_name": "car",
            "conf": 0.9,
            "x1": 60.0,
            "y1": 80.0,
            "x2": 160.0,
            "y2": 160.0,
            "box_width_px": 100.0,
            "box_height_px": 80.0,
            "image_w": width,
            "image_h": height,
            "width_used_m": 1.8,
            "distance_m": 45.2,
            "distance_sigma_m": 0.6,
            "kf_distance_m": 45.0,
            "kf_distance_sigma_m": 0.4,
            "closing_speed_mps": 15.4,
            "closing_speed_sigma_mps": 1.2,
            "closing_speed_ls_mps": 15.0,
            "kf_accepted": True,
        },
        {
            "frame_idx": 1,
            "t_pos_msec": 66.7,
            "t_fps": 1.0 / fps,
            "track_id": 1,
            "class_name": "car",
            "conf": 0.9,
            "x1": 60.0,
            "y1": 80.0,
            "x2": 160.0,
            "y2": 160.0,
            "box_width_px": 100.0,
            "box_height_px": 80.0,
            "image_w": width,
            "image_h": height,
            "width_used_m": 1.8,
            "distance_m": 44.0,
            "distance_sigma_m": 0.6,
            "kf_distance_m": 44.1,
            "kf_distance_sigma_m": 0.5,
            "closing_speed_mps": 14.0,
            "closing_speed_sigma_mps": 6.5,  # > max_sigma_mps -> orange + "closing n/a"
            "closing_speed_ls_mps": "",
            "kf_accepted": True,
        },
        {
            "frame_idx": 2,
            "t_pos_msec": 133.3,
            "t_fps": 2.0 / fps,
            "track_id": 2,
            "class_name": "truck",
            "conf": 0.85,
            "x1": 180.0,
            "y1": 60.0,
            "x2": 290.0,
            "y2": 180.0,
            "box_width_px": 110.0,
            "box_height_px": 120.0,
            "image_w": width,
            "image_h": height,
            "width_used_m": 2.5,
            "distance_m": 72.5,
            "distance_sigma_m": 1.2,
            "kf_distance_m": "",  # fallback to distance_m
            "kf_distance_sigma_m": "",
            "closing_speed_mps": "",
            "closing_speed_sigma_mps": "",
            "closing_speed_ls_mps": "",
            "kf_accepted": "",
        },
    ]
    with in_csv.open("w", encoding="utf-8", newline="") as handle:
        dict_writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_COLUMNS))
        dict_writer.writeheader()
        dict_writer.writerows(rows)

    rc = mod.main(
        [
            "--video",
            str(in_video),
            "--enriched-csv",
            str(in_csv),
            "--out",
            str(out_video),
            "--max-sigma-mps",
            "3.0",
        ]
    )
    assert rc == 0
    assert out_video.exists()
    assert out_video.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_video))
    assert cap.isOpened()
    read_count = 0
    read_shape = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            read_count += 1
            read_shape = frame.shape[:2]
    finally:
        cap.release()

    assert read_count == n_frames
    assert read_shape == (height, width)
