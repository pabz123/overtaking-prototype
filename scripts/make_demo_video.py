"""Render a demo overlay video from original footage and an enriched closing-speed CSV."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

COLOR_GREEN_BGR = (0, 200, 0)
COLOR_ORANGE_BGR = (0, 140, 255)
DISCLAIMER_TEXT = "Research prototype: monocular estimates, not a safety system"


def _parse_optional_float(value: Any) -> float | None:
    """Parse an optional CSV numeric field into a finite float or None."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if np.isfinite(parsed) else None


def _load_enriched_by_frame(csv_path: str | Path) -> dict[int, list[dict[str, Any]]]:
    """Load enriched track rows from CSV and group tracked rows by ``frame_idx``."""
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            raw_tid = (raw.get("track_id") or "").strip()
            if raw_tid == "":
                continue
            frame_idx = int(raw["frame_idx"])
            by_frame[frame_idx].append(
                {
                    "frame_idx": frame_idx,
                    "track_id": int(float(raw_tid)),
                    "class_name": (raw.get("class_name") or "").strip(),
                    "x1": float(raw["x1"]),
                    "y1": float(raw["y1"]),
                    "x2": float(raw["x2"]),
                    "y2": float(raw["y2"]),
                    "distance_m": _parse_optional_float(raw.get("distance_m")),
                    "kf_distance_m": _parse_optional_float(raw.get("kf_distance_m")),
                    "closing_speed_mps": _parse_optional_float(raw.get("closing_speed_mps")),
                    "closing_speed_sigma_mps": _parse_optional_float(
                        raw.get("closing_speed_sigma_mps")
                    ),
                }
            )
    return by_frame


def _draw_text_block(
    frame: np.ndarray,
    lines: list[str],
    origin_x: int,
    bottom_y: int,
    color_bgr: tuple[int, int, int],
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draw a stacked multi-line text label with a dark background box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = 4
    line_gap = 4
    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    max_w = max((w for w, _ in sizes), default=0)
    line_h = max((h for _, h in sizes), default=12)
    block_h = len(lines) * line_h + (len(lines) - 1) * line_gap + 2 * pad
    block_w = max_w + 2 * pad

    img_h, img_w = frame.shape[:2]
    x0 = max(0, min(origin_x, max(0, img_w - block_w)))
    y0 = bottom_y - block_h
    if y0 < 0:
        y0 = 0
    if y0 + block_h > img_h:
        y0 = max(0, img_h - block_h)

    cv2.rectangle(frame, (x0, y0), (x0 + block_w, y0 + block_h), (20, 20, 20), thickness=-1)
    y_cursor = y0 + pad + line_h
    for line in lines:
        cv2.putText(
            frame,
            line,
            (x0 + pad, y_cursor),
            font,
            font_scale,
            color_bgr,
            thickness,
            cv2.LINE_AA,
        )
        y_cursor += line_h + line_gap


def _draw_frame_overlay(
    frame_bgr: np.ndarray,
    rows: list[dict[str, Any]],
    max_sigma_mps: float,
) -> np.ndarray:
    """Draw tracked boxes, three-line estimates, and top-left disclaimer on a frame."""
    annotated = frame_bgr.copy()

    for row in rows:
        x1 = int(round(row["x1"]))
        y1 = int(round(row["y1"]))
        x2 = int(round(row["x2"]))
        y2 = int(round(row["y2"]))

        dist = row["kf_distance_m"] if row["kf_distance_m"] is not None else row["distance_m"]
        speed = row["closing_speed_mps"]
        sigma = row["closing_speed_sigma_mps"]

        reliable = (
            speed is not None
            and sigma is not None
            and sigma <= max_sigma_mps
        )
        color = COLOR_GREEN_BGR if reliable else COLOR_ORANGE_BGR

        line1 = f"ID {row['track_id']} {row['class_name']}"
        line2 = f"D {dist:.1f} m" if dist is not None else "D n/a"
        line3 = f"closing {speed:+.1f} m/s" if reliable else "closing n/a"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        _draw_text_block(annotated, [line1, line2, line3], origin_x=x1, bottom_y=y1 - 4, color_bgr=color)

    # Top-left prototype disclaimer banner
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thick = 2
    (tw, th), _ = cv2.getTextSize(DISCLAIMER_TEXT, font, scale, thick)
    cv2.rectangle(annotated, (8, 8), (8 + tw + 12, 8 + th + 12), (20, 20, 20), thickness=-1)
    cv2.putText(
        annotated,
        DISCLAIMER_TEXT,
        (14, 8 + th + 6),
        font,
        scale,
        (255, 255, 255),
        thick,
        cv2.LINE_AA,
    )
    return annotated


def render_demo_video(
    video_path: str | Path,
    enriched_csv: str | Path,
    out_mp4: str | Path,
    max_sigma_mps: float = 3.0,
) -> tuple[int, int]:
    """Render an annotated demo MP4 matching the source video's size, FPS, and frame count.

    Returns ``(n_frames, n_tracked_rows)``.
    """
    if max_sigma_mps <= 0.0:
        raise ValueError(f"max_sigma_mps must be positive, got {max_sigma_mps}")

    by_frame = _load_enriched_by_frame(enriched_csv)
    n_tracked_rows = sum(len(rows) for rows in by_frame.values())
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    writer_fps = fps if (np.isfinite(fps) and fps > 0.0) else 30.0
    writer: cv2.VideoWriter | None = None
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if writer is None:
                image_h, image_w = int(frame.shape[0]), int(frame.shape[1])
                dst = Path(out_mp4)
                dst.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(dst),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    writer_fps,
                    (image_w, image_h),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open output video writer: {dst}")

            frame_rows = by_frame.get(frame_idx, [])
            writer.write(_draw_frame_overlay(frame, frame_rows, max_sigma_mps=max_sigma_mps))
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return frame_idx, n_tracked_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a demo overlay video from video footage and an enriched closing-speed CSV."
    )
    parser.add_argument("--video", required=True, help="Input source video path.")
    parser.add_argument(
        "--enriched-csv",
        required=True,
        help="Enriched track CSV produced by scripts/run_closing_speed.py.",
    )
    parser.add_argument("--out", required=True, help="Output demo .mp4 video path.")
    parser.add_argument(
        "--max-sigma-mps",
        type=float,
        default=3.0,
        help="Maximum closing-speed sigma (m/s) drawn in green; above shows orange 'closing n/a' (default: 3.0).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        n_frames, n_tracked = render_demo_video(
            video_path=args.video,
            enriched_csv=args.enriched_csv,
            out_mp4=args.out,
            max_sigma_mps=args.max_sigma_mps,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if n_tracked == 0:
        print(
            f"No tracked vehicles in {args.enriched_csv}; "
            "rendered video with disclaimer banner only."
        )
    print(f"Wrote demo overlay video ({n_frames} frames, {n_tracked} tracked boxes) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
