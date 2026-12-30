"""Tests for scripts/run_pipeline.py and empty-data robustness (Task T7)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

from overtake.tracking.track_table import write_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPO_ROOT / "yolo26n.pt"


def _load_script(name: str):
    script_path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_pipeline_dry_run_prints_three_commands_in_order(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Part C test 1: --dry-run prints the 3 commands in order with expected paths."""
    mod = _load_script("run_pipeline.py")
    rc = mod.main(
        [
            "--video",
            "data/raw/sample.mp4",
            "--name",
            "clip_30m",
            "--imgsz",
            "1280",
            "--width-m",
            "1.85",
            "--true-closing-speed",
            "11.1",
            "--results-dir",
            str(tmp_path),
            "--time-col",
            "t_pos_msec",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out

    idx_detect = out.index("run_detection.py")
    idx_speed = out.index("run_closing_speed.py")
    idx_demo = out.index("make_demo_video.py")
    assert idx_detect < idx_speed < idx_demo

    assert str(tmp_path / "clip_30m__1280.csv") in out
    assert str(tmp_path / "enriched" / "clip_30m__1280.csv") in out
    assert str(tmp_path / "plots" / "clip_30m__1280.png") in out
    assert str(tmp_path / "demo" / "clip_30m__1280.mp4") in out
    assert "--width-m 1.85" in out
    assert "--true-closing-speed 11.1" in out
    # Dry run must not write output files
    assert not (tmp_path / "clip_30m__1280.csv").exists()
    assert not (tmp_path / "enriched" / "clip_30m__1280.csv").exists()

    # --no-demo omits make_demo_video.py
    rc_nodemo = mod.main(
        [
            "--video",
            "data/raw/sample.mp4",
            "--name",
            "clip_30m",
            "--results-dir",
            str(tmp_path),
            "--no-demo",
            "--dry-run",
        ]
    )
    assert rc_nodemo == 0
    out_nodemo = capsys.readouterr().out
    assert "run_detection.py" in out_nodemo
    assert "run_closing_speed.py" in out_nodemo
    assert "make_demo_video.py" not in out_nodemo


@pytest.mark.parametrize("case", ["header_only", "untracked_only"])
def test_empty_and_untracked_csvs_handled_gracefully(
    case: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Part C test 2: header-only or track_id=None CSVs finish cleanly across all 3 scripts."""
    run_speed = _load_script("run_closing_speed.py")
    eval_dist = _load_script("evaluate_distance.py")
    make_demo = _load_script("make_demo_video.py")

    tracks_dir = tmp_path / "tracks"
    tracks_dir.mkdir()
    track_csv = tracks_dir / "empty_clip__640.csv"
    if case == "header_only":
        write_csv([], track_csv)
    else:
        write_csv(
            [
                {
                    "frame_idx": 0,
                    "t_pos_msec": 0.0,
                    "t_fps": 0.0,
                    "track_id": None,
                    "class_name": "car",
                    "conf": 0.5,
                    "x1": 10.0,
                    "y1": 20.0,
                    "x2": 60.0,
                    "y2": 70.0,
                    "box_width_px": 50.0,
                    "box_height_px": 50.0,
                    "image_w": 320,
                    "image_h": 240,
                }
            ],
            track_csv,
        )

    cam_yaml = tmp_path / "camera.yaml"
    cam_yaml.write_text(
        "image_width_px: 1920\nimage_height_px: 1080\nhfov_deg: 70.0\nfocal_px: 1371.0\n",
        encoding="utf-8",
    )
    cls_yaml = tmp_path / "classes.yaml"
    cls_yaml.write_text("car: 1.8\ntruck: 2.5\nbus: 2.5\nmotorcycle: 0.8\n", encoding="utf-8")

    # 1. run_closing_speed.py
    enriched_csv = tmp_path / "enriched.csv"
    speed_png = tmp_path / "speed.png"
    with warnings.catch_warnings(record=True) as caught_speed:
        warnings.simplefilter("always")
        rc_speed = run_speed.main(
            [
                "--tracks",
                str(track_csv),
                "--config",
                str(cam_yaml),
                "--classes",
                str(cls_yaml),
                "--out",
                str(enriched_csv),
                "--plot",
                str(speed_png),
            ]
        )
    assert rc_speed == 0
    assert len(caught_speed) == 0
    assert enriched_csv.exists()
    assert speed_png.exists() and speed_png.read_bytes().startswith(b"\x89PNG")
    assert "No tracked vehicles" in capsys.readouterr().out

    # 2. evaluate_distance.py
    clips_csv = tmp_path / "clips.csv"
    clips_csv.write_text(
        "clip_id,true_distance_m,measured_width_m,note\nempty_clip,30.0,,empty test\n",
        encoding="utf-8",
    )
    summary_csv = tmp_path / "summary.csv"
    eval_png = tmp_path / "eval.png"
    with warnings.catch_warnings(record=True) as caught_eval:
        warnings.simplefilter("always")
        rc_eval = eval_dist.main(
            [
                "--tracks-dir",
                str(tracks_dir),
                "--clips",
                str(clips_csv),
                "--config",
                str(cam_yaml),
                "--classes",
                str(cls_yaml),
                "--out",
                str(summary_csv),
                "--plot",
                str(eval_png),
            ]
        )
    assert rc_eval == 0
    assert len(caught_eval) == 0
    assert summary_csv.exists()
    assert eval_png.exists() and eval_png.read_bytes().startswith(b"\x89PNG")
    assert "NOT DETECTED" in capsys.readouterr().out

    # 3. make_demo_video.py
    video_path = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.full((240, 320, 3), 120, dtype=np.uint8))
    writer.release()

    demo_mp4 = tmp_path / "demo.mp4"
    rc_demo = make_demo.main(
        [
            "--video",
            str(video_path),
            "--enriched-csv",
            str(enriched_csv),
            "--out",
            str(demo_mp4),
        ]
    )
    assert rc_demo == 0
    assert demo_mp4.exists() and demo_mp4.stat().st_size > 0
    assert "No tracked vehicles" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="yolo26n.pt weights not present")
def test_run_pipeline_slow_on_blank_2s_video(tmp_path: Path) -> None:
    """Part C test 3: run_pipeline.py with real detector on a 2 s blank video finishes cleanly."""
    video_path = tmp_path / "blank_2s.mp4"
    fps = 15.0
    n_frames = 30  # 2 seconds at 15 fps
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    assert writer.isOpened()
    for _ in range(n_frames):
        writer.write(np.full((240, 320, 3), 128, dtype=np.uint8))
    writer.release()

    results_dir = tmp_path / "results"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_pipeline.py"),
            "--video",
            str(video_path),
            "--name",
            "blank2s",
            "--imgsz",
            "640",
            "--results-dir",
            str(results_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "Traceback" not in proc.stderr
    assert "no tracked vehicles" in proc.stdout.lower()
    assert (results_dir / "blank2s__640.csv").exists()
    assert (results_dir / "enriched" / "blank2s__640.csv").exists()
    assert (results_dir / "plots" / "blank2s__640.png").exists()
    assert (results_dir / "demo" / "blank2s__640.mp4").exists()
