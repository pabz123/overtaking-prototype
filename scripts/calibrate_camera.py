"""Run checkerboard camera calibration on a set of images and update camera.yaml."""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

from overtake.calibration.calibrate import (
    calibrate_from_corners,
    find_corners,
    write_camera_yaml,
)


def _expand_image_patterns(patterns: list[str]) -> list[Path]:
    """Expand one or more glob patterns into a sorted, deduplicated list of paths."""
    matched: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        hits = sorted(glob.glob(pattern, recursive=True))
        if not hits and Path(pattern).is_file():
            hits = [pattern]
        for hit in hits:
            path = Path(hit)
            if path not in seen:
                seen.add(path)
                matched.append(path)
    return matched


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for camera calibration."""
    parser = argparse.ArgumentParser(
        description="Calibrate camera intrinsics from checkerboard images."
    )
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="Glob pattern(s) or paths to calibration images (e.g. 'data/calib/*.jpg').",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=9,
        help="Number of INNER corners per row (default: 9).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Number of INNER corners per column (default: 6).",
    )
    parser.add_argument(
        "--square-mm",
        type=float,
        required=True,
        help="Measured side length of one checkerboard square in millimetres.",
    )
    parser.add_argument(
        "--config",
        default="config/camera.yaml",
        help="Camera YAML file to update (default: config/camera.yaml).",
    )
    parser.add_argument(
        "--allow-tangent",
        action="store_true",
        help="Allow non-zero tangential distortion (sets zero_tangent=False).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for checkerboard camera calibration."""
    args = build_parser().parse_args(argv)

    if args.cols <= 0 or args.rows <= 0:
        print("ERROR: --cols and --rows must be positive integers.", file=sys.stderr)
        return 1
    if args.square_mm <= 0.0:
        print("ERROR: --square-mm must be strictly positive.", file=sys.stderr)
        return 1

    image_paths = _expand_image_patterns(args.images)
    if not image_paths:
        print(f"ERROR: No images matched {args.images!r}.", file=sys.stderr)
        return 1

    pattern_size = (args.cols, args.rows)
    expected_size: tuple[int, int] | None = None
    corner_sets: list[np.ndarray] = []
    usable_paths: list[Path] = []
    skipped_paths: list[Path] = []

    for img_path in image_paths:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"ERROR: Could not read image {img_path}.", file=sys.stderr)
            return 1

        current_size = (int(gray.shape[1]), int(gray.shape[0]))
        if expected_size is None:
            expected_size = current_size
        elif current_size != expected_size:
            print(
                f"ERROR: Image size mismatch for {img_path}: got "
                f"{current_size[0]}x{current_size[1]} px, expected "
                f"{expected_size[0]}x{expected_size[1]} px.",
                file=sys.stderr,
            )
            return 1

        corners = find_corners(gray, pattern_size)
        if corners is None:
            skipped_paths.append(img_path)
        else:
            corner_sets.append(corners)
            usable_paths.append(img_path)

    if skipped_paths:
        print(f"Skipped {len(skipped_paths)} image(s) (checkerboard not detected):")
        for skipped in skipped_paths:
            print(f"  - {skipped}")

    if not corner_sets or expected_size is None:
        print("ERROR: No usable calibration images with detected corners.", file=sys.stderr)
        return 1

    square_size_m = args.square_mm / 1000.0
    result = calibrate_from_corners(
        corner_sets=corner_sets,
        pattern_size=pattern_size,
        square_size_m=square_size_m,
        image_size=expected_size,
        zero_tangent=not args.allow_tangent,
    )

    print("\nPer-image reprojection error (RMS, px):")
    print(f"{'Image':<40} {'Error (px)':>10}")
    print("-" * 52)
    for img_path, err_px in zip(usable_paths, result["per_image_error_px"]):
        print(f"{img_path.name:<40} {err_px:>10.4f}")

    print("\nCalibration summary:")
    print(f"  Usable images: {result['n_images']} / {len(image_paths)}")
    print(f"  Image size:    {expected_size[0]} x {expected_size[1]} px")
    print(f"  fx:            {result['fx']:.3f} px")
    print(f"  fy:            {result['fy']:.3f} px")
    print(f"  cx:            {result['cx']:.3f} px")
    print(f"  cy:            {result['cy']:.3f} px")
    print(f"  dist_coeffs:   {[round(c, 6) for c in result['dist_coeffs']]}")
    print(f"  Final RMS:     {result['rms_px']:.4f} px")

    if result["n_images"] < 10:
        print(
            f"WARNING: Only {result['n_images']} usable images (< 10). "
            "Record more views covering tilts and frame corners for reliable calibration."
        )
    if result["rms_px"] > 1.0:
        print(
            f"WARNING: Final RMS reprojection error is {result['rms_px']:.4f} px (> 1.0 px). "
            "Check for motion blur, board flatness, or outlier frames."
        )
    fx_fy_diff_ratio = abs(result["fx"] - result["fy"]) / max(result["fx"], result["fy"])
    if fx_fy_diff_ratio > 0.02:
        print(
            f"WARNING: fx ({result['fx']:.2f} px) and fy ({result['fy']:.2f} px) "
            f"differ by {fx_fy_diff_ratio * 100.0:.2f}% (> 2%). "
            "Check board aspect ratio, tilts, or lens distortion."
        )

    write_camera_yaml(args.config, result, expected_size)
    print(f"\nUpdated {args.config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
