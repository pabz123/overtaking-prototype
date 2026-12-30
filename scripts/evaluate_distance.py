"""Evaluate monocular distance estimates across E2 ground-truth clips and plot results."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from overtake.calibration.config import get_focal_px, load_camera_config
from overtake.distance.estimate import load_class_widths
from overtake.distance.width_distance import distance_sigma
from overtake.evaluation.distance_eval import evaluate_clip
from overtake.tracking.track_table import read_csv

SUMMARY_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "tag",
    "true_distance_m",
    "measured_width_m",
    "detected",
    "n_frames",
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
    "note",
)


def _parse_track_filename(path: Path) -> tuple[str, str]:
    """Parse ``<clip_id>__<tag>.csv`` or ``<clip_id>.csv`` into ``(clip_id, tag)``."""
    stem = path.stem
    if "__" in stem:
        clip_id, tag = stem.rsplit("__", 1)
        return clip_id, tag
    return stem, "default"


def _load_clips_csv(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load ground-truth clip metadata keyed by ``clip_id``."""
    clips_path = Path(path)
    clips: dict[str, dict[str, Any]] = {}
    with clips_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"clip_id", "true_distance_m"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Clips CSV {clips_path} must contain columns {sorted(required)}, "
                f"got {reader.fieldnames}"
            )
        for raw in reader:
            clip_id = (raw.get("clip_id") or "").strip()
            if not clip_id:
                continue
            true_d = float((raw["true_distance_m"] or "").strip())
            raw_meas = (raw.get("measured_width_m") or "").strip()
            meas_w = float(raw_meas) if raw_meas != "" else None
            note = (raw.get("note") or "").strip()
            clips[clip_id] = {
                "clip_id": clip_id,
                "true_distance_m": true_d,
                "measured_width_m": meas_w,
                "note": note,
            }
    return clips


def _write_summary_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write per-clip evaluation summary rows to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        for row in rows:
            serialised = {
                col: ("" if row.get(col) is None else row[col]) for col in SUMMARY_COLUMNS
            }
            writer.writerow(serialised)
    return out_path


def _print_summary_table(rows: list[dict[str, Any]]) -> None:
    """Print a readable console table of clip evaluation results."""
    header = (
        f"{'Clip':<20} {'Tag':<10} {'True (m)':>9} {'N':>5} "
        f"{'Median (m)':>11} {'Rel Err (%)':>12} {'Rel Err nominal (%)':>20} "
        f"{'Box std (px)':>13} {'Eff / Used W (m)':>18}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        clip_id = str(row["clip_id"])
        tag = str(row["tag"])
        true_d = float(row["true_distance_m"])
        if not row["detected"]:
            print(f"{clip_id:<20} {tag:<10} {true_d:>9.2f} {'0':>5} {'NOT DETECTED':>11}")
        else:
            n_frames = int(row["n_frames"])
            med_d = float(row["median_distance_m"])
            rel_pct = float(row["rel_error"]) * 100.0
            rel_nom = row.get("rel_error_nominal")
            rel_nom_str = f"{float(rel_nom) * 100.0:>+20.2f}" if rel_nom is not None else f"{'--':>20}"
            box_std = float(row["std_box_width_px"])
            eff_w = float(row["effective_width_m"])
            used_w = float(row["width_used_m"])
            w_str = f"{eff_w:.2f} / {used_w:.2f}"
            print(
                f"{clip_id:<20} {tag:<10} {true_d:>9.2f} {n_frames:>5d} "
                f"{med_d:>11.2f} {rel_pct:>+12.2f} {rel_nom_str} "
                f"{box_std:>13.3f} {w_str:>18}"
            )


def _make_evaluation_plot(
    summary_rows: list[dict[str, Any]],
    focal_px: float,
    plot_path: str | Path,
) -> Path:
    """Render two-panel E2 distance evaluation figure and save as PNG."""
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    detected_rows = [r for r in summary_rows if r["detected"]]
    for row in detected_rows:
        by_tag[str(row["tag"])].append(row)

    fig, (ax_dist, ax_err) = plt.subplots(1, 2, figsize=(12, 5))

    all_true = [float(r["true_distance_m"]) for r in summary_rows]
    max_true = max(all_true) if all_true else 100.0
    min_true = min(all_true) if all_true else 10.0

    # Panel (a): Median estimated distance vs. true distance
    ax_dist.plot(
        [0.0, max_true * 1.05],
        [0.0, max_true * 1.05],
        linestyle="--",
        color="black",
        linewidth=1.2,
        label="Ideal (y = x)",
    )
    for tag in sorted(by_tag.keys()):
        pts = sorted(by_tag[tag], key=lambda r: float(r["true_distance_m"]))
        xs = [float(r["true_distance_m"]) for r in pts]
        ys = [float(r["median_distance_m"]) for r in pts]
        ax_dist.plot(xs, ys, marker="o", linewidth=1.5, label=tag)

    ax_dist.set_title("(a) Estimated vs. true distance")
    ax_dist.set_xlabel("True distance (m)")
    ax_dist.set_ylabel("Median estimated distance (m)")
    ax_dist.grid(True, alpha=0.3)
    if not detected_rows:
        ax_dist.text(
            0.5,
            0.5,
            "No tracked vehicles detected",
            ha="center",
            va="center",
            transform=ax_dist.transAxes,
        )
    if ax_dist.get_legend_handles_labels()[0]:
        ax_dist.legend()

    # Panel (b): Relative error (%) vs. true distance with predicted 1-sigma band (box_sigma_px=1.0)
    ax_err.axhline(0.0, linestyle="--", color="black", linewidth=1.0)
    if detected_rows:
        ref_width_m = float(
            np.median([float(r["width_used_m"]) for r in detected_rows])
        )
        d_low = max(1.0, min_true * 0.9)
        d_high = max_true * 1.05
        d_grid = np.linspace(d_low, d_high, 100)
        band_pct = np.array(
            [
                distance_sigma(float(d), 1.0, ref_width_m, focal_px) / float(d) * 100.0
                for d in d_grid
            ]
        )
        ax_err.fill_between(
            d_grid,
            -band_pct,
            band_pct,
            color="gray",
            alpha=0.22,
            label=f"Predicted +/-1 sigma (1 px, W={ref_width_m:.2f} m)",
        )
    else:
        ax_err.text(
            0.5,
            0.5,
            "No tracked vehicles detected",
            ha="center",
            va="center",
            transform=ax_err.transAxes,
        )

    for tag in sorted(by_tag.keys()):
        pts = sorted(by_tag[tag], key=lambda r: float(r["true_distance_m"]))
        xs = [float(r["true_distance_m"]) for r in pts]
        ys = [float(r["rel_error"]) * 100.0 for r in pts]
        ax_err.plot(xs, ys, marker="o", linewidth=1.5, label=tag)

    ax_err.set_title("(b) Relative error vs. true distance")
    ax_err.set_xlabel("True distance (m)")
    ax_err.set_ylabel("Relative error (%)")
    ax_err.grid(True, alpha=0.3)
    if ax_err.get_legend_handles_labels()[0]:
        ax_err.legend()

    fig.tight_layout()
    dst = Path(plot_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=150, format="png")
    plt.close(fig)
    return dst


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for E2 distance evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate monocular distance estimates against E2 ground-truth clips."
    )
    parser.add_argument(
        "--tracks-dir",
        required=True,
        help="Directory containing track CSVs named <clip_id>__<tag>.csv or <clip_id>.csv.",
    )
    parser.add_argument(
        "--clips",
        required=True,
        help="Ground-truth clips CSV (columns: clip_id, true_distance_m, measured_width_m, note).",
    )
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
    parser.add_argument("--out", required=True, help="Output summary CSV path.")
    parser.add_argument("--plot", required=True, help="Output two-panel PNG plot path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for running E2 distance evaluation across a directory of track CSVs."""
    args = build_parser().parse_args(argv)

    tracks_dir = Path(args.tracks_dir)
    if not tracks_dir.is_dir():
        print(f"ERROR: Tracks directory does not exist: {tracks_dir}", file=sys.stderr)
        return 1

    try:
        clips = _load_clips_csv(args.clips)
        camera_cfg = load_camera_config(args.config)
        focal_px = get_focal_px(camera_cfg)
        class_widths = load_class_widths(args.classes)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    matched: list[tuple[dict[str, Any], str, Path]] = []
    for csv_path in sorted(tracks_dir.glob("*.csv")):
        clip_id, tag = _parse_track_filename(csv_path)
        if clip_id in clips:
            matched.append((clips[clip_id], tag, csv_path))

    if not matched:
        print(
            f"ERROR: No track CSVs in {tracks_dir} matched any clip_id in {args.clips}.",
            file=sys.stderr,
        )
        return 1

    matched.sort(key=lambda item: (item[0]["true_distance_m"], item[0]["clip_id"], item[1]))

    summary_rows: list[dict[str, Any]] = []
    for clip_meta, tag, csv_path in matched:
        track_rows = read_csv(csv_path)
        metrics = evaluate_clip(
            rows=track_rows,
            true_distance_m=clip_meta["true_distance_m"],
            focal_px=focal_px,
            class_widths=class_widths,
            measured_width_m=clip_meta["measured_width_m"],
            box_sigma_px=1.0,
        )
        summary_rows.append(
            {
                "clip_id": clip_meta["clip_id"],
                "tag": tag,
                "true_distance_m": clip_meta["true_distance_m"],
                "measured_width_m": clip_meta["measured_width_m"],
                **metrics,
                "note": clip_meta["note"],
            }
        )

    _print_summary_table(summary_rows)
    _write_summary_csv(summary_rows, args.out)
    _make_evaluation_plot(summary_rows, focal_px=focal_px, plot_path=args.plot)
    print(f"\nWrote summary CSV to {args.out}")
    print(f"Wrote plot PNG to {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
