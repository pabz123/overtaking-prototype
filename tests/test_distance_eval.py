"""Unit tests for E2 clip distance evaluation and scripts/evaluate_distance.py."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from overtake.distance.simulate import simulate_box_width
from overtake.evaluation.distance_eval import evaluate_clip, select_main_track
from overtake.tracking.track_table import write_csv

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_evaluate_distance_script():
    script_path = REPO_ROOT / "scripts" / "evaluate_distance.py"
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_select_main_track_longest_ignores_none_and_tiebreaks_by_conf() -> None:
    """2. select_main_track picks longest track, ignores track_id=None, breaks ties by conf."""
    rows = [
        # Many None track_id rows should all be ignored
        {"frame_idx": 0, "track_id": None, "conf": 0.99},
        {"frame_idx": 1, "track_id": None, "conf": 0.99},
        {"frame_idx": 2, "track_id": None, "conf": 0.99},
        {"frame_idx": 3, "track_id": None, "conf": 0.99},
        # Track 1: 2 frames
        {"frame_idx": 0, "track_id": 1, "conf": 0.95},
        {"frame_idx": 1, "track_id": 1, "conf": 0.95},
        # Track 2: 3 frames
        {"frame_idx": 0, "track_id": 2, "conf": 0.70},
        {"frame_idx": 1, "track_id": 2, "conf": 0.75},
        {"frame_idx": 2, "track_id": 2, "conf": 0.72},
    ]
    main = select_main_track(rows)
    assert len(main) == 3
    assert all(r["track_id"] == 2 for r in main)

    # Tie on frame count (2 vs 2) -> higher median conf wins
    tie_rows = [
        {"frame_idx": 0, "track_id": 10, "conf": 0.60},
        {"frame_idx": 1, "track_id": 10, "conf": 0.65},
        {"frame_idx": 0, "track_id": 20, "conf": 0.85},
        {"frame_idx": 1, "track_id": 20, "conf": 0.90},
    ]
    tie_main = select_main_track(tie_rows)
    assert len(tie_main) == 2
    assert all(r["track_id"] == 20 for r in tie_main)

    # Only None track_ids -> []
    assert select_main_track([{"frame_idx": 0, "track_id": None, "conf": 0.8}]) == []
    assert select_main_track([]) == []


def test_evaluate_clip_synthetic_100_frames_at_40m() -> None:
    """3. 100 frames at 40 m (noise_px=0.5): bias, effective width, nominal/measured, 200-seed sigma."""
    true_distance_m = 40.0
    true_width_m = 1.8
    focal_px = 1371.0
    noise_px = 0.5

    # Aggregate check across 200 consecutive seeds (0..199)
    ratios = np.empty(200, dtype=np.float64)
    first_res: dict | None = None
    for seed in range(200):
        rng = np.random.default_rng(seed)
        rows = [
            {
                "frame_idx": frame_idx,
                "track_id": 1,
                "class_name": "car",
                "conf": 0.9,
                "box_width_px": simulate_box_width(
                    distance_m=true_distance_m,
                    real_width_m=true_width_m,
                    focal_px=focal_px,
                    noise_px=noise_px,
                    rng=rng,
                    quantise=False,
                ),
            }
            for frame_idx in range(100)
        ]
        res = evaluate_clip(
            rows=rows,
            true_distance_m=true_distance_m,
            focal_px=focal_px,
            class_widths={"car": true_width_m},
            measured_width_m=None,
            box_sigma_px=noise_px,
        )
        if seed == 0:
            first_res = res
        ratios[seed] = res["std_distance_m"] / res["predicted_sigma_m"]

    assert first_res is not None
    assert first_res["detected"] is True
    assert first_res["n_frames"] == 100
    assert abs(first_res["bias_m"]) < 0.3
    assert abs(first_res["effective_width_m"] - true_width_m) / true_width_m <= 0.02
    assert first_res["std_box_width_px"] > 0.0
    assert first_res["median_distance_nominal_m"] is None
    assert first_res["rel_error_nominal"] is None

    # 200-seed aggregate assertion on std_distance_m / predicted_sigma_m
    median_ratio = float(np.median(ratios))
    frac_in_band = float(np.mean((ratios >= 0.75) & (ratios <= 1.25)))
    assert abs(median_ratio - 1.0) <= 0.03, f"median ratio={median_ratio:.4f}"
    assert frac_in_band >= 0.97, f"fraction in [0.75, 1.25]={frac_in_band:.4f}"

    # Verify nominal vs measured comparison when measured_width_m differs from class width
    rng_nom = np.random.default_rng(0)
    measured_w = 2.0
    measured_rows = [
        {
            "frame_idx": i,
            "track_id": 1,
            "class_name": "car",
            "conf": 0.9,
            "box_width_px": simulate_box_width(
                true_distance_m, measured_w, focal_px, noise_px=noise_px, rng=rng_nom
            ),
        }
        for i in range(100)
    ]
    res_meas = evaluate_clip(
        rows=measured_rows,
        true_distance_m=true_distance_m,
        focal_px=focal_px,
        class_widths={"car": 1.8},
        measured_width_m=measured_w,
        box_sigma_px=noise_px,
    )
    assert abs(res_meas["bias_m"]) < 0.3
    assert res_meas["median_distance_nominal_m"] == pytest.approx(40.0 * (1.8 / 2.0), rel=0.02)
    assert res_meas["rel_error_nominal"] == pytest.approx(-0.10, abs=0.02)
    assert res_meas["std_box_width_px"] == pytest.approx(noise_px, rel=0.25)


def test_evaluate_clip_empty_or_unknown_class_not_detected() -> None:
    """4. Empty rows or unknown class yields detected=False and does not raise."""
    class_widths = {"car": 1.8}
    numeric_keys = (
        "median_distance_m",
        "mean_distance_m",
        "std_distance_m",
        "bias_m",
        "rel_error",
        "median_box_width_px",
        "std_box_width_px",
        "effective_width_m",
        "width_used_m",
        "predicted_sigma_m",
        "median_distance_nominal_m",
        "rel_error_nominal",
    )

    res_empty = evaluate_clip([], true_distance_m=30.0, focal_px=1371.0, class_widths=class_widths)
    assert res_empty["detected"] is False
    for key in numeric_keys:
        assert res_empty[key] is None

    unknown_rows = [
        {"frame_idx": i, "track_id": 1, "class_name": "bicycle", "conf": 0.8, "box_width_px": 50.0}
        for i in range(5)
    ]
    res_unknown = evaluate_clip(
        unknown_rows, true_distance_m=30.0, focal_px=1371.0, class_widths=class_widths
    )
    assert res_unknown["detected"] is False
    for key in numeric_keys:
        assert res_unknown[key] is None


def test_evaluate_distance_cli_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """5. End-to-end CLI run produces summary CSV, PNG plot, and handles missing tracks."""
    mod = _load_evaluate_distance_script()
    tracks_dir = tmp_path / "tracks"
    tracks_dir.mkdir()

    focal_px = 1371.0
    true_w = 1.85
    rng = np.random.default_rng(7)

    def _make_track_rows(dist_m: float, n: int, noise: float) -> list[dict]:
        out = []
        for idx in range(n):
            w_px = simulate_box_width(dist_m, true_w, focal_px, noise_px=noise, rng=rng)
            out.append(
                {
                    "frame_idx": idx,
                    "t_pos_msec": idx * 33.33,
                    "t_fps": idx / 30.0,
                    "track_id": 1,
                    "class_name": "car",
                    "conf": 0.9,
                    "x1": 960.0 - w_px / 2.0,
                    "y1": 500.0,
                    "x2": 960.0 + w_px / 2.0,
                    "y2": 580.0,
                    "box_width_px": w_px,
                    "box_height_px": 80.0,
                    "image_w": 1920,
                    "image_h": 1080,
                }
            )
        return out

    write_csv(_make_track_rows(20.0, 20, 0.4), tracks_dir / "c20__640.csv")
    write_csv(_make_track_rows(20.0, 20, 0.2), tracks_dir / "c20__1280.csv")
    write_csv(_make_track_rows(40.0, 20, 0.4), tracks_dir / "c40__640.csv")
    write_csv(_make_track_rows(40.0, 20, 0.2), tracks_dir / "c40__1280.csv")
    write_csv([], tracks_dir / "c60.csv")  # tag "default", not detected

    clips_csv = tmp_path / "clips.csv"
    clips_csv.write_text(
        "clip_id,true_distance_m,measured_width_m,note\n"
        f"c20,20.0,{true_w},parked sedan\n"
        "c40,40.0,,nominal width fallback\n"
        "c60,60.0,,empty clip\n",
        encoding="utf-8",
    )

    cam_yaml = tmp_path / "camera.yaml"
    cam_yaml.write_text(
        f"image_width_px: 1920\nimage_height_px: 1080\nhfov_deg: 70.0\nfocal_px: {focal_px}\n",
        encoding="utf-8",
    )
    cls_yaml = tmp_path / "classes.yaml"
    cls_yaml.write_text("car: 1.8\ntruck: 2.5\nbus: 2.5\nmotorcycle: 0.8\n", encoding="utf-8")

    out_csv = tmp_path / "summary.csv"
    out_png = tmp_path / "plot.png"

    rc = mod.main(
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
            str(out_csv),
            "--plot",
            str(out_png),
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert "NOT DETECTED" in captured.out
    assert "Rel Err nominal (%)" in captured.out
    assert "Box std (px)" in captured.out
    assert out_csv.exists()
    assert out_png.exists()
    assert out_png.read_bytes().startswith(b"\x89PNG")

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        summary = list(csv.DictReader(handle))

    assert len(summary) == 5
    keys = {(row["clip_id"], row["tag"]) for row in summary}
    assert keys == {
        ("c20", "640"),
        ("c20", "1280"),
        ("c40", "640"),
        ("c40", "1280"),
        ("c60", "default"),
    }
    by_key = {(row["clip_id"], row["tag"]): row for row in summary}
    assert by_key[("c20", "1280")]["detected"] == "True"
    assert float(by_key[("c20", "1280")]["width_used_m"]) == pytest.approx(true_w)
    assert float(by_key[("c20", "1280")]["std_box_width_px"]) > 0.0
    assert float(by_key[("c20", "1280")]["median_distance_nominal_m"]) > 0.0
    assert by_key[("c20", "1280")]["rel_error_nominal"] != ""
    assert float(by_key[("c40", "640")]["width_used_m"]) == pytest.approx(1.8)
    assert by_key[("c40", "640")]["rel_error_nominal"] == ""
    assert by_key[("c60", "default")]["detected"] == "False"

    # Unmatched clips directory exits with error
    empty_dir = tmp_path / "empty_tracks"
    empty_dir.mkdir()
    rc_nomatch = mod.main(
        [
            "--tracks-dir",
            str(empty_dir),
            "--clips",
            str(clips_csv),
            "--config",
            str(cam_yaml),
            "--classes",
            str(cls_yaml),
            "--out",
            str(tmp_path / "s2.csv"),
            "--plot",
            str(tmp_path / "p2.png"),
        ]
    )
    assert rc_nomatch != 0
