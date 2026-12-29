"""Checkerboard camera intrinsic calibration and YAML configuration helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from overtake._validation import require_positive


def _validate_positive_int_pair(pair: tuple[int, int], name: str) -> tuple[int, int]:
    """Validate a 2-tuple of strictly positive integers."""
    if len(pair) != 2:
        raise ValueError(f"{name} must be a 2-tuple of positive integers, got {pair!r}")
    first, second = int(pair[0]), int(pair[1])
    if first <= 0 or second <= 0:
        raise ValueError(f"{name} elements must be strictly positive integers, got {pair!r}")
    return first, second


def find_corners(
    gray_image: np.ndarray,
    pattern_size: tuple[int, int],
) -> np.ndarray | None:
    """Detect and sub-pixel refine inner checkerboard corners in a grayscale image.

    Parameters
    ----------
    gray_image : numpy.ndarray
        Single-channel 2D grayscale image (height x width, uint8).
    pattern_size : tuple[int, int]
        Number of inner corners as ``(cols, rows)``: inner corners per row
        followed by inner corners per column.

    Returns
    -------
    numpy.ndarray or None
        Refined corner pixel coordinates with shape ``(cols * rows, 2)`` and
        dtype ``float32`` (native OpenCV 5.x ``cornerSubPix`` layout), or
        ``None`` if the full pattern was not detected.

    Raises
    ------
    ValueError
        If ``gray_image`` is not a 2D array or ``pattern_size`` is invalid.
    """
    if not isinstance(gray_image, np.ndarray) or gray_image.ndim != 2:
        raise ValueError("gray_image must be a 2D grayscale numpy array")
    cols, rows = _validate_positive_int_pair(pattern_size, "pattern_size")

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray_image, (cols, rows), flags=flags)
    if not found or corners is None:
        return None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    refined = cv2.cornerSubPix(
        gray_image,
        corners,
        winSize=(11, 11),
        zeroZone=(-1, -1),
        criteria=criteria,
    )
    return np.asarray(refined, dtype=np.float32).reshape(-1, 2)


def calibrate_from_corners(
    corner_sets: Sequence[np.ndarray],
    pattern_size: tuple[int, int],
    square_size_m: float,
    image_size: tuple[int, int],
    zero_tangent: bool = True,
) -> dict[str, Any]:
    """Calibrate pinhole camera intrinsics from detected checkerboard corner sets.

    Constructs planar 3D board points on ``Z = 0`` spaced by ``square_size_m``
    metres, runs ``cv2.calibrateCamera``, and computes per-image RMS
    reprojection errors in pixels via ``cv2.projectPoints``.

    Parameters
    ----------
    corner_sets : Sequence[numpy.ndarray]
        Sequence of detected 2D corner coordinate arrays in pixels, one per
        calibration view, each containing ``cols * rows`` points.
    pattern_size : tuple[int, int]
        Number of inner corners as ``(cols, rows)``: inner corners per row
        followed by inner corners per column.
    square_size_m : float
        Physical side length of one checkerboard square in metres (must be > 0).
    image_size : tuple[int, int]
        Image dimensions as ``(width_px, height_px)`` in pixels.
    zero_tangent : bool, optional
        If True (default), fix tangential distortion coefficients ``p1`` and
        ``p2`` to zero via ``cv2.CALIB_ZERO_TANGENT_DIST``. This stabilises
        principal-point estimation for smartphone lenses where tangential
        distortion is negligible.

    Returns
    -------
    dict[str, Any]
        Calibration summary with keys:
        - ``fx`` (float): horizontal focal length in pixels.
        - ``fy`` (float): vertical focal length in pixels.
        - ``cx`` (float): principal point x-coordinate in pixels.
        - ``cy`` (float): principal point y-coordinate in pixels.
        - ``dist_coeffs`` (list[float]): OpenCV distortion coefficients.
        - ``rms_px`` (float): overall RMS reprojection error in pixels.
        - ``per_image_error_px`` (list[float]): per-image RMS reprojection error in pixels.
        - ``n_images`` (int): number of views used in calibration.

    Raises
    ------
    ValueError
        If ``corner_sets`` is empty, any corner array has the wrong point count,
        or ``pattern_size``, ``square_size_m``, or ``image_size`` is invalid.
    """
    if len(corner_sets) == 0:
        raise ValueError("corner_sets must contain at least one set of detected corners")
    cols, rows = _validate_positive_int_pair(pattern_size, "pattern_size")
    sq_m = require_positive(square_size_m, "square_size_m")
    img_w, img_h = _validate_positive_int_pair(image_size, "image_size")

    n_corners = cols * rows
    objp = np.zeros((n_corners, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(sq_m)

    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    for idx, corners in enumerate(corner_sets):
        arr = np.asarray(corners, dtype=np.float32)
        if arr.shape == (n_corners, 2):
            arr = arr.reshape(n_corners, 1, 2)
        elif arr.shape != (n_corners, 1, 2):
            raise ValueError(
                f"corner_sets[{idx}] must have shape ({n_corners}, 1, 2) or "
                f"({n_corners}, 2), got {arr.shape}"
            )
        object_points.append(objp)
        image_points.append(arr)

    flags = cv2.CALIB_ZERO_TANGENT_DIST if zero_tangent else 0
    rms_px, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        (img_w, img_h),
        None,
        None,
        flags=flags,
    )

    per_image_error_px: list[float] = []
    for obj_pts, img_pts, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(
            obj_pts,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        diff = projected.reshape(-1, 2).astype(np.float64) - img_pts.reshape(-1, 2).astype(
            np.float64
        )
        image_rms = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
        per_image_error_px.append(image_rms)

    return {
        "fx": float(camera_matrix[0, 0]),
        "fy": float(camera_matrix[1, 1]),
        "cx": float(camera_matrix[0, 2]),
        "cy": float(camera_matrix[1, 2]),
        "dist_coeffs": [float(c) for c in dist_coeffs.ravel()],
        "rms_px": float(rms_px),
        "per_image_error_px": per_image_error_px,
        "n_images": int(len(image_points)),
    }


def write_camera_yaml(
    path: str | Path,
    result: Mapping[str, Any],
    image_size: tuple[int, int],
    notes: str = "",
) -> None:
    """Update a camera configuration YAML file with intrinsic calibration results.

    Loads the existing YAML at ``path`` (if present), updates ONLY the keys
    ``image_width_px``, ``image_height_px``, ``focal_px`` (set to ``fx``),
    ``fy_px``, ``cx_px``, ``cy_px``, ``dist_coeffs``, ``calibration_rms_px``,
    and ``calibrated_on`` (today's ISO date), and leaves all other existing keys
    unchanged.

    Parameters
    ----------
    path : str or pathlib.Path
        Destination camera YAML file path.
    result : Mapping[str, Any]
        Calibration dictionary as returned by :func:`calibrate_from_corners`.
    image_size : tuple[int, int]
        Calibration image dimensions as ``(width_px, height_px)`` in pixels.
    notes : str, optional
        Optional human-readable note written as a YAML header comment without
        adding extra YAML keys. Defaults to ``""``.

    Raises
    ------
    ValueError
        If ``image_size`` is invalid or the existing YAML file does not contain
        a mapping.
    """
    img_w, img_h = _validate_positive_int_pair(image_size, "image_size")
    yaml_path = Path(path)

    data: dict[str, Any] = {}
    if yaml_path.exists():
        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected a YAML mapping in {yaml_path}, got {type(loaded).__name__}")
            data = dict(loaded)

    data["image_width_px"] = int(img_w)
    data["image_height_px"] = int(img_h)
    data["focal_px"] = float(result["fx"])
    data["fy_px"] = float(result["fy"])
    data["cx_px"] = float(result["cx"])
    data["cy_px"] = float(result["cy"])
    data["dist_coeffs"] = [float(c) for c in result["dist_coeffs"]]
    data["calibration_rms_px"] = float(result["rms_px"])
    data["calibrated_on"] = date.today().isoformat()

    yaml_text = yaml.safe_dump(data, sort_keys=False)
    if notes:
        comment_lines = "\n".join(f"# {line}" for line in notes.splitlines())
        yaml_text = f"{comment_lines}\n{yaml_text}"

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_text, encoding="utf-8")
