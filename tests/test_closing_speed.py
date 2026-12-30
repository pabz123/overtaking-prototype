"""Unit tests for Kalman closing-speed estimation, least-squares slope, and CLI."""

from __future__ import annotations

import copy
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from overtake.distance.estimate import add_distance
from overtake.distance.simulate import simulate_box_width
from overtake.distance.width_distance import distance_sigma
from overtake.speed.closing_speed import (
    ClosingSpeedFilter,
    add_closing_speed,
    ls_closing_speed,
)
from overtake.tracking.track_table import write_csv

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_run_closing_speed_script():
    script_path = REPO_ROOT / "scripts" / "run_closing_speed.py"
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_constant_approach_kalman_accuracy_and_smoothing() -> None:
    """1. D(t)=100-20t for t in [0, 4] s at 30 fps: t>=1 s MAE < 2.0 m/s, RMSE >=5x better than diff."""
    fps = 30.0
    dt = 1.0 / fps
    n_frames = int(round(4.0 * fps)) + 1  # t in [0, 4.0] s inclusive
    times_s = np.arange(n_frames, dtype=np.float64) * dt
    true_u = 20.0
    true_d = 100.0 - true_u * times_s

    real_width_m = 1.8
    focal_px = 1371.0
    noise_px = 0.5
    rng = np.random.default_rng(0)

    raw_rows = [
        {
            "frame_idx": i,
            "t_fps": float(times_s[i]),
            "track_id": 1,
            "class_name": "car",
            "box_width_px": simulate_box_width(
                distance_m=float(true_d[i]),
                real_width_m=real_width_m,
                focal_px=focal_px,
                noise_px=noise_px,
                rng=rng,
                quantise=False,
            ),
        }
        for i in range(n_frames)
    ]

    dist_rows = add_distance(
        raw_rows,
        focal_px=focal_px,
        class_widths={"car": real_width_m},
        box_sigma_px=noise_px,
    )

    kf = ClosingSpeedFilter(q_accel=1.0)
    kf_speeds = np.empty(n_frames, dtype=np.float64)
    raw_dists = np.empty(n_frames, dtype=np.float64)
    for i, row in enumerate(dist_rows):
        raw_dists[i] = float(row["distance_m"])
        out = kf.update(
            t_s=float(row["t_fps"]),
            distance_m=raw_dists[i],
            distance_sigma_m=float(row["distance_sigma_m"]),
        )
        kf_speeds[i] = out["closing_speed_mps"]

    # Frame-to-frame differencing closing speed: u[i] = -(D[i] - D[i-1]) / dt
    diff_speeds = np.full(n_frames, np.nan, dtype=np.float64)
    diff_speeds[1:] = -(raw_dists[1:] - raw_dists[:-1]) / dt

    mask = times_s >= 1.0
    kf_errors = kf_speeds[mask] - true_u
    diff_errors = diff_speeds[mask] - true_u

    kf_mae = float(np.mean(np.abs(kf_errors)))
    kf_rmse = float(np.sqrt(np.mean(kf_errors ** 2)))
    diff_rmse = float(np.sqrt(np.mean(diff_errors ** 2)))

    assert kf_mae < 2.0, f"kf_mae={kf_mae:.4f} m/s (limit 2.0)"
    assert diff_rmse / kf_rmse >= 5.0, (
        f"RMSE ratio={diff_rmse / kf_rmse:.2f} (kf_rmse={kf_rmse:.4f}, diff_rmse={diff_rmse:.4f})"
    )


def test_ls_closing_speed_noise_matches_formula() -> None:
    """2. 5000 windows (N=10, dt=1/30 s, sigma=1.0 m): std within 10% of theory."""
    n_win = 10
    dt = 1.0 / 30.0
    sigma = 1.0
    n_trials = 5_000
    rng = np.random.default_rng(0)

    times_win = np.arange(n_win, dtype=np.float64) * dt
    slopes = np.empty(n_trials, dtype=np.float64)
    for k in range(n_trials):
        dists = 50.0 + rng.normal(0.0, sigma, size=n_win)
        est = ls_closing_speed(times_win, dists, window=n_win)
        if k == 0:
            assert np.all(np.isnan(est[: n_win - 1]))
        slopes[k] = est[-1]

    empirical_std = float(np.std(slopes, ddof=1))
    theoretical_std = sigma / (dt * np.sqrt(n_win * (n_win ** 2 - 1) / 12.0))
    rel_diff = abs(empirical_std - theoretical_std) / theoretical_std
    assert rel_diff <= 0.10, (
        f"empirical_std={empirical_std:.4f}, theoretical_std={theoretical_std:.4f}, "
        f"rel_diff={rel_diff:.4f}"
    )


def test_single_outlier_rejected_with_small_speed_impact() -> None:
    """3. Single 1.5x distance outlier is rejected and changes closing speed by < 1.5 m/s."""
    dt = 1.0 / 30.0
    real_width_m = 1.8
    focal_px = 1371.0
    noise_px = 0.5
    rng = np.random.default_rng(1)

    kf = ClosingSpeedFilter(q_accel=1.0, gate_sigma=4.0, max_rejects=3)
    prev_out = None
    for i in range(60):
        t = i * dt
        d_true = 80.0 - 15.0 * t
        sig = distance_sigma(d_true, noise_px, real_width_m, focal_px)
        d_meas = d_true + float(rng.normal(0.0, sig))
        prev_out = kf.update(t, d_meas, sig)
    assert prev_out is not None
    speed_before = prev_out["closing_speed_mps"]

    # Inject a single 1.5x outlier frame
    t_out = 60 * dt
    d_true_out = 80.0 - 15.0 * t_out
    sig_out = distance_sigma(d_true_out, noise_px, real_width_m, focal_px)
    outlier_res = kf.update(t_out, d_true_out * 1.5, sig_out)

    assert outlier_res["accepted"] is False
    assert abs(outlier_res["closing_speed_mps"] - speed_before) < 1.5

    # Next clean frame is accepted normally and resets rejection counter
    t_next = 61 * dt
    d_true_next = 80.0 - 15.0 * t_next
    sig_next = distance_sigma(d_true_next, noise_px, real_width_m, focal_px)
    next_res = kf.update(t_next, d_true_next, sig_next)
    assert next_res["accepted"] is True


def test_persistent_jump_reinitialises_after_max_rejects() -> None:
    """4. Persistent jump 60 m -> 30 m re-initialises after max_rejects and converges within 2 m."""
    dt = 1.0 / 30.0
    max_rejects = 3
    sig_60 = distance_sigma(60.0, 0.5, 1.8, 1371.0)
    sig_30 = distance_sigma(30.0, 0.5, 1.8, 1371.0)

    kf = ClosingSpeedFilter(q_accel=1.0, gate_sigma=4.0, max_rejects=max_rejects)
    for i in range(30):
        out = kf.update(i * dt, 60.0, sig_60)
        assert out["accepted"] is True

    # Persistent jump to 30 m: first max_rejects frames trigger gate, re-initialising on frame max_rejects
    jump_outputs = []
    for j in range(max_rejects):
        out = kf.update((30 + j) * dt, 30.0, sig_30)
        jump_outputs.append(out)
        assert out["accepted"] is False

    # Re-initialisation has triggered on the max_rejects-th rejected frame
    assert abs(jump_outputs[-1]["distance_m"] - 30.0) < 1e-6

    # Within 10 further frames, filter tracks the new 30 m distance within 2 m
    rng = np.random.default_rng(2)
    last_out = None
    for k in range(10):
        d_meas = 30.0 + float(rng.normal(0.0, sig_30))
        last_out = kf.update((30 + max_rejects + k) * dt, d_meas, sig_30)
        assert last_out["accepted"] is True

    assert last_out is not None
    assert abs(last_out["distance_m"] - 30.0) < 2.0


def test_gap_of_11_missing_frames_recovers_cleanly() -> None:
    """5. Gap of 11 missing frames: no exception, distance < 3 m and closing speed < 4 m/s error."""
    dt = 1.0 / 30.0
    true_u = 20.0
    real_width_m = 1.8
    focal_px = 1371.0
    noise_px = 0.5
    rng = np.random.default_rng(3)

    kf = ClosingSpeedFilter(q_accel=1.0)
    # Feed frames 0..59 (2.0 s)
    for i in range(60):
        t = i * dt
        d_true = 100.0 - true_u * t
        w_px = simulate_box_width(d_true, real_width_m, focal_px, noise_px=noise_px, rng=rng)
        d_meas = focal_px * real_width_m / w_px
        sig = distance_sigma(d_meas, noise_px, real_width_m, focal_px)
        kf.update(t, d_meas, sig)

    # Skip 11 frames (frames 60..70 missing); next observation is frame 71
    frame_after = 71
    t_after = frame_after * dt
    d_true_after = 100.0 - true_u * t_after
    w_after = simulate_box_width(
        d_true_after, real_width_m, focal_px, noise_px=noise_px, rng=rng
    )
    d_meas_after = focal_px * real_width_m / w_after
    sig_after = distance_sigma(d_meas_after, noise_px, real_width_m, focal_px)

    res = kf.update(t_after, d_meas_after, sig_after)
    assert res["accepted"] is True
    assert abs(res["distance_m"] - d_true_after) < 3.0
    assert abs(res["closing_speed_mps"] - true_u) < 4.0


def test_add_closing_speed_interleaved_tracks_immutable_and_unknown_none() -> None:
    """6. Two interleaved tracks get separate speeds; inputs unmutated; unknown/None -> None."""
    dt = 1.0 / 30.0
    focal_px = 1371.0
    class_widths = {"car": 1.8, "truck": 2.5}

    rows = []
    for i in range(60):
        t = i * dt
        # Track 1: car approaching at 20 m/s from 100 m
        d1 = 100.0 - 20.0 * t
        w1 = simulate_box_width(d1, 1.8, focal_px)
        rows.append(
            {
                "frame_idx": i,
                "t_fps": t,
                "t_pos_msec": t * 1000.0,
                "track_id": 1,
                "class_name": "car",
                "conf": 0.9,
                "box_width_px": w1,
            }
        )
        # Track 2: truck approaching at 8 m/s from 90 m
        d2 = 90.0 - 8.0 * t
        w2 = simulate_box_width(d2, 2.5, focal_px)
        rows.append(
            {
                "frame_idx": i,
                "t_fps": t,
                "t_pos_msec": t * 1000.0,
                "track_id": 2,
                "class_name": "truck",
                "conf": 0.85,
                "box_width_px": w2,
            }
        )

    # Add rows with track_id=None and unknown class
    rows.append(
        {
            "frame_idx": 60,
            "t_fps": 60 * dt,
            "t_pos_msec": 60 * dt * 1000.0,
            "track_id": None,
            "class_name": "car",
            "conf": 0.7,
            "box_width_px": 50.0,
        }
    )
    rows.append(
        {
            "frame_idx": 61,
            "t_fps": 61 * dt,
            "t_pos_msec": 61 * dt * 1000.0,
            "track_id": 3,
            "class_name": "bicycle",
            "conf": 0.7,
            "box_width_px": 40.0,
        }
    )

    snapshot = copy.deepcopy(rows)
    out = add_closing_speed(
        rows=rows,
        focal_px=focal_px,
        class_widths=class_widths,
        box_sigma_px=0.5,
        time_col="t_fps",
        q_accel=1.0,
        window=10,
    )

    # Input rows must not be mutated
    assert rows == snapshot
    assert len(out) == len(rows)

    track1_last = [r for r in out if r["track_id"] == 1][-1]
    track2_last = [r for r in out if r["track_id"] == 2][-1]
    assert abs(track1_last["closing_speed_mps"] - 20.0) < 0.5
    assert abs(track2_last["closing_speed_mps"] - 8.0) < 0.5
    assert abs(track1_last["closing_speed_ls_mps"] - 20.0) < 0.1
    assert abs(track2_last["closing_speed_ls_mps"] - 8.0) < 0.1

    kf_keys = (
        "kf_distance_m",
        "kf_distance_sigma_m",
        "closing_speed_mps",
        "closing_speed_sigma_mps",
        "closing_speed_ls_mps",
        "kf_accepted",
    )
    for bad_row in (out[-2], out[-1]):
        for key in kf_keys:
            assert bad_row[key] is None

    # Verify t_pos_msec yields the same closing speeds as t_fps
    out_msec = add_closing_speed(
        rows=rows,
        focal_px=focal_px,
        class_widths=class_widths,
        box_sigma_px=0.5,
        time_col="t_pos_msec",
        q_accel=1.0,
        window=10,
    )
    t1_msec_last = [r for r in out_msec if r["track_id"] == 1][-1]
    assert t1_msec_last["closing_speed_mps"] == pytest.approx(
        track1_last["closing_speed_mps"], rel=1e-6
    )


def test_filter_update_raises_for_non_positive_dt() -> None:
    """7. ClosingSpeedFilter.update raises ValueError when dt <= 0."""
    kf = ClosingSpeedFilter()
    kf.update(t_s=1.0, distance_m=50.0, distance_sigma_m=1.0)

    with pytest.raises(ValueError):
        kf.update(t_s=1.0, distance_m=49.0, distance_sigma_m=1.0)

    with pytest.raises(ValueError):
        kf.update(t_s=0.5, distance_m=48.0, distance_sigma_m=1.0)


def test_add_closing_speed_skips_duplicate_timestamps_with_warning() -> None:
    """T6 Part A: duplicated timestamps do not raise, leave skipped rows None, and warn once."""
    focal_px = 1371.0
    class_widths = {"car": 1.8}
    dt = 1.0 / 30.0

    # Frame 1 and frame 2 repeat timestamp of frame 0; frame 4 repeats frame 3
    timestamps_ms = [0.0, 0.0, 0.0, 100.0, 100.0, 200.0, 300.0]
    rows = []
    for idx, t_ms in enumerate(timestamps_ms):
        d = 60.0 - 15.0 * (t_ms / 1000.0)
        w_px = simulate_box_width(d, 1.8, focal_px)
        rows.append(
            {
                "frame_idx": idx,
                "t_pos_msec": t_ms,
                "track_id": 1,
                "class_name": "car",
                "conf": 0.9,
                "box_width_px": w_px,
            }
        )

    with pytest.warns(UserWarning, match=r"Skipped 3 row\(s\)"):
        out = add_closing_speed(
            rows=rows,
            focal_px=focal_px,
            class_widths=class_widths,
            box_sigma_px=0.5,
            time_col="t_pos_msec",
            window=3,
        )

    kf_keys = (
        "kf_distance_m",
        "kf_distance_sigma_m",
        "closing_speed_mps",
        "closing_speed_sigma_mps",
        "closing_speed_ls_mps",
        "kf_accepted",
    )
    # Skipped indices: 1, 2 (dup of 0.0) and 4 (dup of 100.0)
    for skipped_idx in (1, 2, 4):
        for key in kf_keys:
            assert out[skipped_idx][key] is None

    # Kept indices: 0, 3, 5, 6 have valid Kalman outputs
    for kept_idx in (0, 3, 5, 6):
        assert out[kept_idx]["kf_distance_m"] is not None
        assert out[kept_idx]["closing_speed_mps"] is not None
        assert out[kept_idx]["kf_accepted"] is True
    # 3rd kept sample (index 5) has valid 3-frame LS speed
    assert out[5]["closing_speed_ls_mps"] == pytest.approx(15.0, abs=0.2)


def test_run_closing_speed_cli_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end test of scripts/run_closing_speed.py writing CSV, PNG, and stats."""
    mod = _load_run_closing_speed_script()
    focal_px = 1371.0
    dt = 1.0 / 30.0
    rng = np.random.default_rng(5)

    track_rows = []
    for i in range(60):
        t = i * dt
        d_true = 100.0 - 20.0 * t
        w_px = simulate_box_width(d_true, 1.8, focal_px, noise_px=0.5, rng=rng)
        track_rows.append(
            {
                "frame_idx": i,
                "t_pos_msec": t * 1000.0,
                "t_fps": t,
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

    tracks_csv = tmp_path / "tracks.csv"
    write_csv(track_rows, tracks_csv)

    cam_yaml = tmp_path / "camera.yaml"
    cam_yaml.write_text(
        f"image_width_px: 1920\nimage_height_px: 1080\nhfov_deg: 70.0\nfocal_px: {focal_px}\n",
        encoding="utf-8",
    )
    cls_yaml = tmp_path / "classes.yaml"
    cls_yaml.write_text("car: 1.8\ntruck: 2.5\nbus: 2.5\nmotorcycle: 0.8\n", encoding="utf-8")

    out_csv = tmp_path / "speed.csv"
    out_png = tmp_path / "speed.png"

    rc = mod.main(
        [
            "--tracks",
            str(tracks_csv),
            "--config",
            str(cam_yaml),
            "--classes",
            str(cls_yaml),
            "--out",
            str(out_csv),
            "--plot",
            str(out_png),
            "--box-sigma-px",
            "0.5",
            "--true-closing-speed",
            "20.0",
        ]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert "Mean error (Kalman - true):" in captured.out
    assert "Std of Kalman closing speed:" in captured.out
    assert out_csv.exists()
    assert out_png.exists()
    assert out_png.read_bytes().startswith(b"\x89PNG")

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 60
    assert float(written[-1]["closing_speed_mps"]) == pytest.approx(20.0, abs=3.0)
