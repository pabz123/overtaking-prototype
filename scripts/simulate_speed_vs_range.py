"""SIMULATION: Monte Carlo study of monocular closing-speed error vs. range.

This script uses synthetic pinhole projections and Gaussian pixel noise to
evaluate ClosingSpeedFilter and 10-frame least-squares closing-speed errors
across highway range bins. Outputs are strictly SIMULATION results, never
field measurements.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from overtake.calibration.config import get_focal_px, load_camera_config
from overtake.distance.simulate import simulate_box_width
from overtake.distance.width_distance import distance_from_width, distance_sigma
from overtake.speed.closing_speed import ClosingSpeedFilter, ls_closing_speed

RANGE_BINS: tuple[tuple[float, float], ...] = (
    (500.0, 400.0),
    (400.0, 300.0),
    (300.0, 250.0),
    (250.0, 200.0),
    (200.0, 150.0),
    (150.0, 100.0),
    (100.0, 50.0),
)

CSV_COLUMNS: tuple[str, ...] = (
    "noise_px",
    "range_bin_m",
    "bin_high_m",
    "bin_low_m",
    "bin_mid_m",
    "n_kf_frames",
    "kf_rms_mps",
    "kf_within_10pct",
    "n_ls_frames",
    "ls_rms_mps",
    "ls_within_10pct",
    "true_closing_speed_mps",
    "focal_px",
    "seeds",
)


def _assign_bin_index(true_distance_m: float) -> int | None:
    """Return the index in RANGE_BINS containing ``true_distance_m``, or None."""
    last_idx = len(RANGE_BINS) - 1
    for idx, (hi, lo) in enumerate(RANGE_BINS):
        if idx == last_idx:
            if lo <= true_distance_m <= hi:
                return idx
        else:
            if lo < true_distance_m <= hi:
                return idx
    return None


def run_simulation(
    closing_speed_mps: float,
    start_range_m: float,
    end_range_m: float,
    fps: float,
    noise_levels_px: list[float],
    seeds: int,
    width_m: float,
    focal_px: float,
    q_accel: float = 1.0,
    ls_window: int = 10,
) -> list[dict[str, Any]]:
    """Run synthetic closing-speed simulation across noise levels, seeds, and range bins."""
    if closing_speed_mps <= 0.0:
        raise ValueError(f"closing_speed_mps must be positive, got {closing_speed_mps}")
    if start_range_m <= end_range_m or end_range_m <= 0.0:
        raise ValueError(
            f"Require start_range_m > end_range_m > 0, got {start_range_m}, {end_range_m}"
        )
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}")
    if width_m <= 0.0:
        raise ValueError(f"width_m must be positive, got {width_m}")

    dt = 1.0 / fps
    duration_s = (start_range_m - end_range_m) / closing_speed_mps
    n_frames = int(np.floor(duration_s * fps)) + 1
    times_s = np.arange(n_frames, dtype=np.float64) * dt
    true_dists = start_range_m - closing_speed_mps * times_s
    # Keep only frames with true_dist >= end_range_m
    valid_mask = true_dists >= end_range_m - 1e-9
    times_s = times_s[valid_mask]
    true_dists = true_dists[valid_mask]
    bin_indices = [_assign_bin_index(float(d)) for d in true_dists]

    tol_mps = 0.10 * closing_speed_mps
    summary_rows: list[dict[str, Any]] = []

    for noise_px in noise_levels_px:
        if noise_px <= 0.0:
            raise ValueError(f"noise_px must be strictly positive, got {noise_px}")

        kf_errors_by_bin: list[list[float]] = [[] for _ in RANGE_BINS]
        ls_errors_by_bin: list[list[float]] = [[] for _ in RANGE_BINS]

        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            valid_t: list[float] = []
            valid_d_est: list[float] = []
            valid_sig_d: list[float] = []
            valid_bins: list[int | None] = []

            for t_val, d_true, b_idx in zip(times_s, true_dists, bin_indices):
                w_px = simulate_box_width(
                    distance_m=float(d_true),
                    real_width_m=width_m,
                    focal_px=focal_px,
                    noise_px=noise_px,
                    rng=rng,
                    quantise=False,
                )
                if w_px <= 0.0:
                    continue
                d_est = distance_from_width(w_px, width_m, focal_px)
                sig_d = distance_sigma(d_est, noise_px, width_m, focal_px)
                valid_t.append(float(t_val))
                valid_d_est.append(d_est)
                valid_sig_d.append(sig_d)
                valid_bins.append(b_idx)

            if not valid_t:
                continue

            ls_u = ls_closing_speed(valid_t, valid_d_est, window=ls_window)
            kf = ClosingSpeedFilter(q_accel=q_accel)
            for t_val, d_est, sig_d, ls_val, b_idx in zip(
                valid_t, valid_d_est, valid_sig_d, ls_u, valid_bins
            ):
                kf_out = kf.update(t_s=t_val, distance_m=d_est, distance_sigma_m=sig_d)
                if b_idx is None:
                    continue
                kf_errors_by_bin[b_idx].append(kf_out["closing_speed_mps"] - closing_speed_mps)
                if np.isfinite(ls_val):
                    ls_errors_by_bin[b_idx].append(float(ls_val) - closing_speed_mps)

        for b_idx, (hi, lo) in enumerate(RANGE_BINS):
            kf_errs = np.asarray(kf_errors_by_bin[b_idx], dtype=np.float64)
            ls_errs = np.asarray(ls_errors_by_bin[b_idx], dtype=np.float64)

            kf_rms = float(np.sqrt(np.mean(kf_errs ** 2))) if kf_errs.size > 0 else float("nan")
            kf_pct = (
                float(np.mean(np.abs(kf_errs) <= tol_mps) * 100.0)
                if kf_errs.size > 0
                else float("nan")
            )
            ls_rms = float(np.sqrt(np.mean(ls_errs ** 2))) if ls_errs.size > 0 else float("nan")
            ls_pct = (
                float(np.mean(np.abs(ls_errs) <= tol_mps) * 100.0)
                if ls_errs.size > 0
                else float("nan")
            )

            summary_rows.append(
                {
                    "noise_px": float(noise_px),
                    "range_bin_m": f"{int(hi)}-{int(lo)}",
                    "bin_high_m": float(hi),
                    "bin_low_m": float(lo),
                    "bin_mid_m": float((hi + lo) / 2.0),
                    "n_kf_frames": int(kf_errs.size),
                    "kf_rms_mps": kf_rms,
                    "kf_within_10pct": kf_pct,
                    "n_ls_frames": int(ls_errs.size),
                    "ls_rms_mps": ls_rms,
                    "ls_within_10pct": ls_pct,
                    "true_closing_speed_mps": float(closing_speed_mps),
                    "focal_px": float(focal_px),
                    "seeds": int(seeds),
                }
            )

    return summary_rows


def _write_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in CSV_COLUMNS})
    return out_path


def _print_table(
    rows: list[dict[str, Any]],
    closing_speed_mps: float,
    focal_px: float,
    width_m: float,
    fps: float,
    seeds: int,
) -> None:
    print(
        f"SIMULATION: closing-speed error against range "
        f"(u={closing_speed_mps:g} m/s, W={width_m:g} m, f={focal_px:.1f} px, "
        f"fps={fps:g}, seeds={seeds}, q_accel=1.0)"
    )
    print(f"10% target threshold: +/- {0.10 * closing_speed_mps:.2f} m/s\n")
    header = (
        f"{'Noise (px)':>10} {'Range bin (m)':>14} {'N (KF)':>8} "
        f"{'KF RMS (m/s)':>13} {'KF <=10% (%)':>13} "
        f"{'LS RMS (m/s)':>13} {'LS <=10% (%)':>13}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['noise_px']:>10.2f} {row['range_bin_m']:>14} {row['n_kf_frames']:>8d} "
            f"{row['kf_rms_mps']:>13.2f} {row['kf_within_10pct']:>13.1f} "
            f"{row['ls_rms_mps']:>13.2f} {row['ls_within_10pct']:>13.1f}"
        )


def _make_plot(
    rows: list[dict[str, Any]],
    closing_speed_mps: float,
    out_png: str | Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    noise_levels = sorted({float(r["noise_px"]) for r in rows})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for idx, noise_px in enumerate(noise_levels):
        subset = sorted(
            [r for r in rows if float(r["noise_px"]) == noise_px],
            key=lambda r: float(r["bin_mid_m"]),
        )
        mids = [float(r["bin_mid_m"]) for r in subset]
        kf_rms = [float(r["kf_rms_mps"]) for r in subset]
        ls_rms = [float(r["ls_rms_mps"]) for r in subset]
        color = colors[idx % len(colors)]

        ax.plot(
            mids,
            kf_rms,
            marker="o",
            linewidth=2.0,
            color=color,
            label=f"Kalman (noise = {noise_px:g} px)",
        )
        ax.plot(
            mids,
            ls_rms,
            marker="s",
            linestyle="--",
            linewidth=1.5,
            color=color,
            alpha=0.8,
            label=f"10-frame LS (noise = {noise_px:g} px)",
        )

    target_10pct = 0.10 * closing_speed_mps
    ax.axhline(
        target_10pct,
        linestyle=":",
        color="black",
        linewidth=1.5,
        label=f"10% of true speed ({target_10pct:.1f} m/s)",
    )

    ax.set_yscale("log")
    ax.set_title("SIMULATION: closing-speed error against range")
    ax.set_xlabel("True range bin midpoint (m)")
    ax.set_ylabel("Closing-speed RMS error (m/s, log scale)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    dst = Path(out_png)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=150, format="png")
    plt.close(fig)
    return dst


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SIMULATION: evaluate monocular closing-speed RMS error across range bins."
    )
    parser.add_argument(
        "--closing-speed",
        type=float,
        default=40.0,
        help="True closing speed in m/s (default: 40).",
    )
    parser.add_argument(
        "--start-range",
        type=float,
        default=500.0,
        help="Starting true distance in metres (default: 500).",
    )
    parser.add_argument(
        "--end-range",
        type=float,
        default=50.0,
        help="Ending true distance in metres (default: 50).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Simulated camera frame rate in FPS (default: 30).",
    )
    parser.add_argument(
        "--noise-px",
        type=float,
        nargs="+",
        default=[0.5, 1.0],
        help="Bounding-box width noise standard deviations in pixels (default: 0.5 1.0).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=50,
        help="Number of Monte Carlo seeds per noise level (default: 50).",
    )
    parser.add_argument(
        "--width-m",
        type=float,
        default=1.8,
        help="Simulated vehicle width in metres (default: 1.8).",
    )
    parser.add_argument(
        "--config",
        default="config/camera.yaml",
        help="Camera config YAML path (default: config/camera.yaml).",
    )
    parser.add_argument("--out", required=True, help="Output PNG plot path.")
    parser.add_argument("--out-csv", required=True, help="Output summary CSV path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        camera_cfg = load_camera_config(args.config)
        focal_px = get_focal_px(camera_cfg)
        rows = run_simulation(
            closing_speed_mps=args.closing_speed,
            start_range_m=args.start_range,
            end_range_m=args.end_range,
            fps=args.fps,
            noise_levels_px=args.noise_px,
            seeds=args.seeds,
            width_m=args.width_m,
            focal_px=focal_px,
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    _print_table(
        rows=rows,
        closing_speed_mps=args.closing_speed,
        focal_px=focal_px,
        width_m=args.width_m,
        fps=args.fps,
        seeds=args.seeds,
    )
    _write_csv(rows, args.out_csv)
    _make_plot(rows, closing_speed_mps=args.closing_speed, out_png=args.out)
    print(f"\nSIMULATION outputs written: {args.out_csv}, {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
