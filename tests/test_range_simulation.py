"""Tests for scripts/simulate_speed_vs_range.py (T6 Part B)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_sim_script():
    script_path = REPO_ROOT / "scripts" / "simulate_speed_vs_range.py"
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_simulate_speed_vs_range_runs_reproducible_and_monotone_range_trend(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Part B tests (1), (2), (3): outputs exist, reproducible, 100-50 m RMS < 500-400 m RMS."""
    mod = _load_sim_script()
    cam_yaml = tmp_path / "camera.yaml"
    cam_yaml.write_text(
        "image_width_px: 1920\nimage_height_px: 1080\nhfov_deg: 70.0\nfocal_px: 1371.0\n",
        encoding="utf-8",
    )

    out_png_1 = tmp_path / "run1.png"
    out_csv_1 = tmp_path / "run1.csv"
    rc1 = mod.main(
        [
            "--seeds",
            "3",
            "--config",
            str(cam_yaml),
            "--out",
            str(out_png_1),
            "--out-csv",
            str(out_csv_1),
        ]
    )
    assert rc1 == 0
    captured = capsys.readouterr()
    assert "SIMULATION" in captured.out

    # (1) PNG and CSV exist and are non-empty
    assert out_png_1.exists()
    assert out_png_1.read_bytes().startswith(b"\x89PNG")
    assert out_csv_1.exists()

    # (2) Second run with the same seeds yields identical numbers
    out_png_2 = tmp_path / "run2.png"
    out_csv_2 = tmp_path / "run2.csv"
    rc2 = mod.main(
        [
            "--seeds",
            "3",
            "--config",
            str(cam_yaml),
            "--out",
            str(out_png_2),
            "--out-csv",
            str(out_csv_2),
        ]
    )
    assert rc2 == 0
    assert out_csv_1.read_text(encoding="utf-8") == out_csv_2.read_text(encoding="utf-8")

    # (3) For noise 0.5 px, Kalman RMS error in 100-50 m bin < 500-400 m bin
    with out_csv_1.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    # 7 range bins * 2 default noise levels = 14 rows
    assert len(rows) == 14
    by_key = {(float(r["noise_px"]), r["range_bin_m"]): r for r in rows}
    rms_near = float(by_key[(0.5, "100-50")]["kf_rms_mps"])
    rms_far = float(by_key[(0.5, "500-400")]["kf_rms_mps"])
    assert rms_near < rms_far
