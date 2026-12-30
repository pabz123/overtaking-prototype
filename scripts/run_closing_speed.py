"""Run distance and Kalman closing-speed estimation on a track CSV and plot results."""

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
from overtake.distance.estimate import load_class_widths
from overtake.evaluation.distance_eval import select_main_track
from overtake.speed.closing_speed import add_closing_speed
from overtake.tracking.track_table import COLUMNS as TRACK_COLUMNS
from overtake.tracking.track_table import read_csv

OUTPUT_COLUMNS: tuple[str, ...] = TRACK_COLUMNS + (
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


def _time_seconds(row: dict[str, Any], time_col: str) -> float:
    """Extract row timestamp in seconds."""
    val = float(row[time_col])
    if time_col == "t_pos_msec" or time_col.endswith("_msec"):
        return val / 1000.0
    return val


def _write_enriched_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write distance- and closing-speed-augmented track rows to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        for row in rows:
            serialised = {
                col: ("" if row.get(col) is None else row[col]) for col in OUTPUT_COLUMNS
            }
            writer.writerow(serialised)
    return out_path


def _plot_main_track(
    main_track: list[dict[str, Any]],
    time_col: str,
    plot_path: str | Path,
    true_closing_speed: float | None = None,
) -> Path:
    """Plot raw vs. Kalman distance and LS vs. Kalman closing speed for the main track."""
    valid = [
        row
        for row in main_track
        if row.get("kf_distance_m") is not None and row.get(time_col) is not None
    ]
    valid.sort(key=lambda r: _time_seconds(r, time_col))

    fig, (ax_dist, ax_speed) = plt.subplots(1, 2, figsize=(12, 5))

    if valid:
        times = np.array([_time_seconds(r, time_col) for r in valid], dtype=np.float64)
        raw_d = np.array([float(r["distance_m"]) for r in valid], dtype=np.float64)
        kf_d = np.array([float(r["kf_distance_m"]) for r in valid], dtype=np.float64)
        kf_u = np.array([float(r["closing_speed_mps"]) for r in valid], dtype=np.float64)
        kf_u_sig = np.array(
            [float(r["closing_speed_sigma_mps"]) for r in valid], dtype=np.float64
        )
        ls_u = np.array(
            [
                np.nan
                if r["closing_speed_ls_mps"] is None
                else float(r["closing_speed_ls_mps"])
                for r in valid
            ],
            dtype=np.float64,
        )

        # Panel (a): raw vs. Kalman distance
        ax_dist.plot(
            times,
            raw_d,
            marker=".",
            linestyle="none",
            alpha=0.5,
            label="Raw pinhole distance",
        )
        ax_dist.plot(times, kf_d, linewidth=2.0, label="Kalman distance")

        # Panel (b): 10-frame LS vs. Kalman closing speed with +/-1 sigma band
        ax_speed.plot(
            times,
            ls_u,
            linewidth=1.2,
            alpha=0.75,
            label="10-frame least-squares",
        )
        ax_speed.plot(times, kf_u, linewidth=2.0, label="Kalman closing speed")
        ax_speed.fill_between(
            times,
            kf_u - kf_u_sig,
            kf_u + kf_u_sig,
            alpha=0.22,
            label="Kalman +/-1 sigma",
        )
    else:
        ax_dist.text(
            0.5,
            0.5,
            "No tracked vehicles detected",
            ha="center",
            va="center",
            transform=ax_dist.transAxes,
        )
        ax_speed.text(
            0.5,
            0.5,
            "No tracked vehicles detected",
            ha="center",
            va="center",
            transform=ax_speed.transAxes,
        )

    if true_closing_speed is not None:
        ax_speed.axhline(
            true_closing_speed,
            linestyle="--",
            color="black",
            linewidth=1.3,
            label=f"True closing speed ({true_closing_speed:.2f} m/s)",
        )

    ax_dist.set_title("(a) Distance vs. time")
    ax_dist.set_xlabel("Time (s)")
    ax_dist.set_ylabel("Distance (m)")
    ax_dist.grid(True, alpha=0.3)
    if ax_dist.get_legend_handles_labels()[0]:
        ax_dist.legend()

    ax_speed.set_title("(b) Closing speed vs. time (positive = approaching)")
    ax_speed.set_xlabel("Time (s)")
    ax_speed.set_ylabel("Closing speed (m/s, positive = approaching)")
    ax_speed.grid(True, alpha=0.3)
    if ax_speed.get_legend_handles_labels()[0]:
        ax_speed.legend()

    fig.tight_layout()
    dst = Path(plot_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=150, format="png")
    plt.close(fig)
    return dst


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for closing-speed estimation."""
    parser = argparse.ArgumentParser(
        description="Estimate monocular distance and Kalman closing speed from a track CSV."
    )
    parser.add_argument("--tracks", required=True, help="Input track CSV from run_detection.py.")
    parser.add_argument(
        "--config",
        default="config/camera.yaml",
        help="Camera config YAML path (default: config/camera.yaml).",
    )
    parser.add_argument(
        "--classes",
        default="config/classes.yaml",
        help="Nominal class widths YAML path (default: config/classes.yaml).",
    )
    parser.add_argument("--out", required=True, help="Output enriched CSV path.")
    parser.add_argument("--plot", required=True, help="Output two-panel PNG plot path.")
    parser.add_argument(
        "--time-col",
        default="t_fps",
        help="Timestamp column to use: 't_fps' (s) or 't_pos_msec' (ms) (default: t_fps).",
    )
    parser.add_argument(
        "--width-m",
        type=float,
        default=None,
        help="Optional measured vehicle width in metres (overrides class width).",
    )
    parser.add_argument(
        "--box-sigma-px",
        type=float,
        default=1.0,
        help="Assumed bounding-box width standard deviation in pixels (default: 1.0).",
    )
    parser.add_argument(
        "--true-closing-speed",
        type=float,
        default=None,
        help="Optional reference true closing speed in m/s (positive = approaching).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for running distance + closing-speed estimation on a track CSV."""
    args = build_parser().parse_args(argv)

    try:
        camera_cfg = load_camera_config(args.config)
        focal_px = get_focal_px(camera_cfg)
        class_widths = load_class_widths(args.classes)
        rows = read_csv(args.tracks)
        enriched = add_closing_speed(
            rows=rows,
            focal_px=focal_px,
            class_widths=class_widths,
            box_sigma_px=args.box_sigma_px,
            width_override_m=args.width_m,
            time_col=args.time_col,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    _write_enriched_csv(enriched, args.out)
    main_track = select_main_track(enriched)
    _plot_main_track(
        main_track=main_track,
        time_col=args.time_col,
        plot_path=args.plot,
        true_closing_speed=args.true_closing_speed,
    )

    valid_main = sorted(
        [
            r
            for r in main_track
            if r.get("closing_speed_mps") is not None and r.get(args.time_col) is not None
        ],
        key=lambda r: _time_seconds(r, args.time_col),
    )

    print(f"Processed {len(enriched)} row(s); main track has {len(valid_main)} valid frame(s).")
    if not valid_main:
        print(f"No tracked vehicles found in {args.tracks}; wrote empty plot and enriched CSV.")
    if args.true_closing_speed is not None:
        if len(valid_main) < 2:
            print("WARNING: Not enough valid main-track frames to evaluate second-half closing speed.")
        else:
            second_half = valid_main[len(valid_main) // 2 :]
            speeds = np.array(
                [float(r["closing_speed_mps"]) for r in second_half], dtype=np.float64
            )
            errors = speeds - float(args.true_closing_speed)
            mean_err = float(np.mean(errors))
            std_speed = float(np.std(speeds, ddof=1)) if len(speeds) > 1 else 0.0
            print(
                f"Second half of main track ({len(second_half)} frames, "
                f"true = {args.true_closing_speed:.2f} m/s, positive = approaching):"
            )
            print(f"  Mean error (Kalman - true): {mean_err:+.3f} m/s")
            print(f"  Std of Kalman closing speed: {std_speed:.3f} m/s")

    print(f"Wrote enriched CSV to {args.out}")
    print(f"Wrote plot PNG to {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
