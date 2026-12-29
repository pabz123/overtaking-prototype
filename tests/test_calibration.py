"""Unit tests for checkerboard camera calibration utilities, config loader, and scripts."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from overtake.calibration.calibrate import (
    calibrate_from_corners,
    find_corners,
    write_camera_yaml,
)
from overtake.calibration.config import get_focal_px, load_camera_config
from overtake.distance.width_distance import focal_length_px

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    """Load a script from scripts/ as a Python module for testing."""
    script_path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _render_checkerboard_image(
    inner_cols: int = 9,
    inner_rows: int = 6,
    square_px: int = 80,
    margin_px: int = 100,
) -> np.ndarray:
    """Render a synthetic grayscale checkerboard with white border."""
    squares_x = inner_cols + 1
    squares_y = inner_rows + 1
    width = squares_x * square_px + 2 * margin_px
    height = squares_y * square_px + 2 * margin_px
    img = np.full((height, width), 255, dtype=np.uint8)
    for r in range(squares_y):
        for c in range(squares_x):
            if (r + c) % 2 == 0:
                x1 = margin_px + c * square_px
                y1 = margin_px + r * square_px
                cv2.rectangle(
                    img,
                    (x1, y1),
                    (x1 + square_px - 1, y1 + square_px - 1),
                    0,
                    thickness=-1,
                )
    return img


def _generate_synthetic_corner_sets(
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    pattern_size: tuple[int, int],
    square_size_m: float,
    image_size: tuple[int, int],
    noise_px: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Project a 9x6 checkerboard across 12 full-frame poses and add Gaussian noise."""
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), dtype=np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_m
    board_center = np.array(
        [(cols - 1) * square_size_m / 2.0, (rows - 1) * square_size_m / 2.0, 0.0]
    )

    # 12 diverse poses: rotations up to 35 deg about x and y (plus in-plane
    # roll so the long board axis spans both image axes), distances 0.8 to 1.6 m,
    # spanning all four corners, edges, and centre of the 1920x1080 frame.
    # Tuple format: (rx_deg, ry_deg, rz_deg, center_x_m, center_y_m, depth_z_m)
    poses_deg_and_center = [
        (35.0, 35.0, 5.0, -0.40, -0.20, 0.80),
        (-35.0, -35.0, -5.0, 0.40, -0.20, 0.80),
        (35.0, -35.0, 10.0, -0.40, 0.20, 0.82),
        (-35.0, 35.0, -10.0, 0.40, 0.20, 0.82),
        (35.0, 0.0, 45.0, 0.00, -0.20, 0.85),
        (-35.0, 0.0, -45.0, 0.00, 0.20, 0.85),
        (0.0, 35.0, 90.0, -0.45, 0.00, 0.90),
        (0.0, -35.0, -90.0, 0.45, 0.00, 0.90),
        (35.0, -30.0, 20.0, -0.50, -0.26, 1.05),
        (-35.0, 30.0, -20.0, 0.50, 0.26, 1.15),
        (32.0, 32.0, -15.0, 0.60, -0.32, 1.35),
        (-32.0, -32.0, 15.0, -0.60, 0.34, 1.60),
    ]

    corner_sets: list[np.ndarray] = []
    for rx_deg, ry_deg, rz_deg, bx, by, tz in poses_deg_and_center:
        rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
        rot_x = np.array(
            [[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]]
        )
        rot_y = np.array(
            [[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]]
        )
        rot_z = np.array(
            [[np.cos(rz), -np.sin(rz), 0.0], [np.sin(rz), np.cos(rz), 0.0], [0.0, 0.0, 1.0]]
        )
        rot_mat = rot_z @ rot_y @ rot_x
        rvec, _ = cv2.Rodrigues(rot_mat)
        tvec = (np.array([bx, by, tz], dtype=np.float64) - rot_mat @ board_center).reshape(3, 1)

        projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
        noisy = projected + rng.normal(0.0, noise_px, size=projected.shape)

        # Ensure synthetic board points lie cleanly within the 1920x1080 image.
        pts = noisy.reshape(-1, 2)
        assert np.all(pts[:, 0] > 0.0) and np.all(pts[:, 0] < image_size[0])
        assert np.all(pts[:, 1] > 0.0) and np.all(pts[:, 1] < image_size[1])

        corner_sets.append(noisy.astype(np.float32))
    return corner_sets


def test_calibrate_from_synthetic_corners_20_seeds() -> None:
    """1. Over 20 seeds (zero_tangent=True): fx within 1.5%, cx/cy within 10 px, RMS < 0.5."""
    pattern_size = (9, 6)
    square_size_m = 0.025
    image_size = (1920, 1080)
    true_fx = 1371.0
    true_fy = 1371.0
    true_cx = 960.0
    true_cy = 540.0
    camera_matrix = np.array(
        [[true_fx, 0.0, true_cx], [0.0, true_fy, true_cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    for seed in range(20):
        rng = np.random.default_rng(seed)
        corner_sets = _generate_synthetic_corner_sets(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            pattern_size=pattern_size,
            square_size_m=square_size_m,
            image_size=image_size,
            noise_px=0.2,
            rng=rng,
        )
        result = calibrate_from_corners(
            corner_sets=corner_sets,
            pattern_size=pattern_size,
            square_size_m=square_size_m,
            image_size=image_size,
            zero_tangent=True,
        )

        assert result["n_images"] == 12
        assert len(result["per_image_error_px"]) == 12
        assert result["dist_coeffs"][2] == 0.0
        assert result["dist_coeffs"][3] == 0.0
        assert abs(result["fx"] - true_fx) / true_fx <= 0.015, f"seed {seed}: fx={result['fx']}"
        assert abs(result["cx"] - true_cx) <= 10.0, f"seed {seed}: cx={result['cx']}"
        assert abs(result["cy"] - true_cy) <= 10.0, f"seed {seed}: cy={result['cy']}"
        assert result["rms_px"] < 0.5, f"seed {seed}: rms={result['rms_px']}"
        combined_rms = float(np.sqrt(np.mean(np.square(result["per_image_error_px"]))))
        assert abs(combined_rms - result["rms_px"]) < 1e-4


def test_calibrate_with_mild_radial_distortion_10_seeds() -> None:
    """1b. Mild radial distortion (k1=-0.05, k2=0.01, p1=p2=0), 10 seeds: fx within 2%."""
    pattern_size = (9, 6)
    square_size_m = 0.025
    image_size = (1920, 1080)
    true_fx = 1371.0
    true_fy = 1371.0
    true_cx = 960.0
    true_cy = 540.0
    camera_matrix = np.array(
        [[true_fx, 0.0, true_cx], [0.0, true_fy, true_cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.array([[-0.05], [0.01], [0.0], [0.0], [0.0]], dtype=np.float64)

    for seed in range(10):
        rng = np.random.default_rng(seed)
        corner_sets = _generate_synthetic_corner_sets(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            pattern_size=pattern_size,
            square_size_m=square_size_m,
            image_size=image_size,
            noise_px=0.2,
            rng=rng,
        )
        result = calibrate_from_corners(
            corner_sets=corner_sets,
            pattern_size=pattern_size,
            square_size_m=square_size_m,
            image_size=image_size,
            zero_tangent=True,
        )

        assert abs(result["fx"] - true_fx) / true_fx <= 0.02, f"seed {seed}: fx={result['fx']}"
        assert result["rms_px"] < 0.5, f"seed {seed}: rms={result['rms_px']}"


def test_find_corners_on_rendered_checkerboard() -> None:
    """2. find_corners detects all cols*rows inner corners on a rendered checkerboard."""
    cols, rows = 9, 6
    img = _render_checkerboard_image(inner_cols=cols, inner_rows=rows)
    corners = find_corners(img, (cols, rows))

    assert corners is not None
    assert corners.shape == (cols * rows, 2)
    assert len(corners) == cols * rows
    assert corners.dtype == np.float32


def test_find_corners_returns_none_on_blank_image() -> None:
    """find_corners returns None when no checkerboard is present."""
    blank = np.full((480, 640), 128, dtype=np.uint8)
    assert find_corners(blank, (9, 6)) is None


def test_write_camera_yaml_preserves_unrelated_keys(tmp_path: Path) -> None:
    """3. write_camera_yaml keeps unrelated keys intact and updates only listed keys."""
    yaml_path = tmp_path / "camera.yaml"
    initial = {
        "image_width_px": 1280,
        "image_height_px": 720,
        "hfov_deg": 70.0,
        "focal_px": None,
        "camera_height_m": 1.25,
        "tilt_deg": -2.5,
    }
    yaml_path.write_text(yaml.safe_dump(initial, sort_keys=False), encoding="utf-8")

    calib_result = {
        "fx": 1370.5,
        "fy": 1372.1,
        "cx": 961.2,
        "cy": 539.4,
        "dist_coeffs": [0.01, -0.02, 0.0, 0.0, 0.005],
        "rms_px": 0.28,
        "per_image_error_px": [0.27, 0.29],
        "n_images": 2,
    }
    write_camera_yaml(
        yaml_path,
        calib_result,
        image_size=(1920, 1080),
        notes="test calibration note",
    )

    updated = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    # Unrelated keys preserved
    assert updated["hfov_deg"] == 70.0
    assert updated["camera_height_m"] == 1.25
    assert updated["tilt_deg"] == -2.5
    # Listed keys updated
    assert updated["image_width_px"] == 1920
    assert updated["image_height_px"] == 1080
    assert updated["focal_px"] == pytest.approx(1370.5)
    assert updated["fy_px"] == pytest.approx(1372.1)
    assert updated["cx_px"] == pytest.approx(961.2)
    assert updated["cy_px"] == pytest.approx(539.4)
    assert updated["dist_coeffs"] == pytest.approx([0.01, -0.02, 0.0, 0.0, 0.005])
    assert updated["calibration_rms_px"] == pytest.approx(0.28)
    assert updated["calibrated_on"] == date.today().isoformat()
    # Exact key set check (no extra keys injected)
    assert set(updated.keys()) == {
        "image_width_px",
        "image_height_px",
        "hfov_deg",
        "focal_px",
        "camera_height_m",
        "tilt_deg",
        "fy_px",
        "cx_px",
        "cy_px",
        "dist_coeffs",
        "calibration_rms_px",
        "calibrated_on",
    }


def test_load_camera_config_and_get_focal_px_paths(tmp_path: Path) -> None:
    """Config loader validates mappings and get_focal_px handles all three paths."""
    cfg_file = tmp_path / "camera.yaml"
    cfg_file.write_text(
        "image_width_px: 1920\nhfov_deg: 70.0\nfocal_px: 1412.5\n",
        encoding="utf-8",
    )
    loaded = load_camera_config(cfg_file)
    assert loaded["focal_px"] == pytest.approx(1412.5)

    # Path 1: calibrated focal_px present -> returned directly with no warning
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f_calibrated = get_focal_px(loaded)
    assert f_calibrated == pytest.approx(1412.5)
    assert len(caught) == 0

    # Path 2: focal_px is None -> fallback to hfov_deg with warning
    uncalibrated = {"image_width_px": 1920, "hfov_deg": 70.0, "focal_px": None}
    with pytest.warns(UserWarning, match="focal_px not calibrated; using hfov_deg assumption"):
        f_assumed = get_focal_px(uncalibrated)
    assert f_assumed == pytest.approx(focal_length_px(1920, 70.0))

    # Path 3: neither focal_px nor (image_width_px, hfov_deg) -> ValueError
    with pytest.raises(ValueError):
        get_focal_px({"focal_px": None, "image_width_px": 1920})
    with pytest.raises(ValueError):
        get_focal_px({})

    # Non-mapping YAML raises ValueError
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_camera_config(bad_file)


def test_make_checkerboard_produces_pdf(tmp_path: Path) -> None:
    """4. make_checkerboard writes a non-empty A4 PDF file and rejects oversized boards."""
    mod = _load_script_module("make_checkerboard.py")
    out_pdf = tmp_path / "board.pdf"
    rc = mod.main(["--cols", "10", "--rows", "7", "--square-mm", "25", "--out", str(out_pdf)])

    assert rc == 0
    assert out_pdf.exists()
    content = out_pdf.read_bytes()
    assert len(content) > 0
    assert content.startswith(b"%PDF-")

    # Oversized board must warn and exit non-zero
    oversized_pdf = tmp_path / "too_big.pdf"
    rc_fail = mod.main(
        ["--cols", "15", "--rows", "10", "--square-mm", "30", "--out", str(oversized_pdf)]
    )
    assert rc_fail != 0
    assert not oversized_pdf.exists()


def test_extract_frames_from_synthetic_video(tmp_path: Path) -> None:
    """extract_frames saves every Nth frame from a video and reports count and size."""
    mod = _load_script_module("extract_frames.py")
    video_path = tmp_path / "sample.avi"
    out_dir = tmp_path / "frames"

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (320, 240))
    assert writer.isOpened()
    for idx in range(10):
        frame = np.full((240, 320, 3), idx * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    rc = mod.main(["--video", str(video_path), "--out-dir", str(out_dir), "--every", "3"])
    assert rc == 0
    saved_files = sorted(out_dir.glob("*.jpg"))
    # Frames 0, 3, 6, 9 -> 4 frames
    assert len(saved_files) == 4


def test_calibrate_camera_cli_size_mismatch_and_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """calibrate_camera.py rejects mismatched image sizes and runs cleanly on valid images."""
    mod = _load_script_module("calibrate_camera.py")
    board = _render_checkerboard_image(inner_cols=9, inner_rows=6, square_px=60, margin_px=80)

    # Size mismatch check
    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    cv2.imwrite(str(mismatch_dir / "img0.png"), board)
    cv2.imwrite(str(mismatch_dir / "img1.png"), cv2.resize(board, (640, 480)))
    rc_mismatch = mod.main(
        [
            "--images",
            str(mismatch_dir / "*.png"),
            "--square-mm",
            "25",
            "--config",
            str(tmp_path / "cam_mismatch.yaml"),
        ]
    )
    assert rc_mismatch != 0

    # End-to-end with 3 distinct perspective warps + 1 blank image (skipped) -> triggers <10 warning
    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    h, w = board.shape
    src_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst_quads = [
        np.array([[40, 30], [w - 60, 50], [w - 30, h - 40], [20, h - 20]], dtype=np.float32),
        np.array([[70, 60], [w - 30, 20], [w - 50, h - 60], [50, h - 30]], dtype=np.float32),
        np.array([[30, 70], [w - 50, 40], [w - 80, h - 20], [60, h - 50]], dtype=np.float32),
    ]
    for i, dst_quad in enumerate(dst_quads):
        mat = cv2.getPerspectiveTransform(src_quad, dst_quad)
        warped = cv2.warpPerspective(board, mat, (w, h), borderValue=255)
        cv2.imwrite(str(valid_dir / f"view_{i}.png"), warped)
    cv2.imwrite(str(valid_dir / "blank.png"), np.full((h, w), 128, dtype=np.uint8))

    cfg_path = tmp_path / "camera.yaml"
    cfg_path.write_text(
        "image_width_px: 1920\nimage_height_px: 1080\nhfov_deg: 70.0\n"
        "focal_px: null\ncamera_height_m: null\ntilt_deg: null\n",
        encoding="utf-8",
    )

    rc_ok = mod.main(
        [
            "--images",
            str(valid_dir / "*.png"),
            "--cols",
            "9",
            "--rows",
            "6",
            "--square-mm",
            "25",
            "--config",
            str(cfg_path),
        ]
    )
    assert rc_ok == 0
    captured = capsys.readouterr()
    assert "blank.png" in captured.out
    assert "WARNING: Only 3 usable images (< 10)." in captured.out
    written = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert written["hfov_deg"] == 70.0
    assert written["image_width_px"] == w
    assert written["image_height_px"] == h
    assert written["focal_px"] > 0.0
    # Default zero_tangent=True keeps p1 and p2 at 0.0
    assert written["dist_coeffs"][2] == 0.0
    assert written["dist_coeffs"][3] == 0.0
