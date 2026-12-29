"""Monocular distance estimation from bounding-box width using a pinhole camera model."""

from __future__ import annotations

import numpy as np

from overtake._validation import require_non_negative, require_positive


def focal_length_px(image_width_px: float, hfov_deg: float) -> float:
    """Compute pinhole focal length in pixels from image width and horizontal field of view.

    Uses the exact relation:
        f = (image_width_px / 2) / tan(hfov_deg / 2 in radians)

    Parameters
    ----------
    image_width_px : float
        Horizontal image resolution in pixels (must be > 0).
    hfov_deg : float
        Horizontal field of view in degrees (must satisfy 0 < hfov_deg < 180).

    Returns
    -------
    float
        Camera focal length in pixels.

    Raises
    ------
    ValueError
        If image_width_px <= 0, hfov_deg is not in (0, 180), or either input is non-finite.
    """
    width = require_positive(image_width_px, "image_width_px")
    hfov = float(hfov_deg)
    if not np.isfinite(hfov) or hfov <= 0.0 or hfov >= 180.0:
        raise ValueError(
            f"hfov_deg must be finite and strictly between 0 and 180 degrees, got {hfov_deg!r}"
        )
    half_angle_rad = np.deg2rad(hfov / 2.0)
    return float((width / 2.0) / np.tan(half_angle_rad))


def distance_from_width(
    box_width_px: float,
    real_width_m: float,
    focal_px: float,
) -> float:
    """Estimate distance to a vehicle from its apparent bounding-box width.

    Uses the exact pinhole relation:
        D = f * W / w

    Parameters
    ----------
    box_width_px : float
        Apparent vehicle bounding-box width in pixels (must be > 0).
    real_width_m : float
        Real vehicle width in metres (must be > 0).
    focal_px : float
        Camera focal length in pixels (must be > 0).

    Returns
    -------
    float
        Estimated distance to the vehicle in metres.

    Raises
    ------
    ValueError
        If any argument is non-positive or non-finite.
    """
    w = require_positive(box_width_px, "box_width_px")
    real_w = require_positive(real_width_m, "real_width_m")
    f = require_positive(focal_px, "focal_px")
    return float(f * real_w / w)


def distance_sigma(
    distance_m: float,
    box_width_sigma_px: float,
    real_width_m: float,
    focal_px: float,
) -> float:
    """Compute first-order distance standard deviation from bounding-box width uncertainty.

    Uses the exact propagation formula:
        sigma_D = D**2 * sigma_w / (f * W)

    Parameters
    ----------
    distance_m : float
        Vehicle distance in metres (must be > 0).
    box_width_sigma_px : float
        Standard deviation of the measured bounding-box width in pixels (must be >= 0).
    real_width_m : float
        Real vehicle width in metres (must be > 0).
    focal_px : float
        Camera focal length in pixels (must be > 0).

    Returns
    -------
    float
        Estimated distance uncertainty (one standard deviation) in metres.

    Raises
    ------
    ValueError
        If distance_m, real_width_m, or focal_px is non-positive, if
        box_width_sigma_px is negative, or if any input is non-finite.
    """
    d = require_positive(distance_m, "distance_m")
    sigma_w = require_non_negative(box_width_sigma_px, "box_width_sigma_px")
    real_w = require_positive(real_width_m, "real_width_m")
    f = require_positive(focal_px, "focal_px")
    return float((d ** 2) * sigma_w / (f * real_w))
