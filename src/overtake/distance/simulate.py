"""Synthetic pinhole bounding-box width simulator for unit testing only.

This module is strictly for testing and verifying distance-estimation code;
its outputs must never be presented as real field measurements.
"""

from __future__ import annotations

import numpy as np

from overtake._validation import require_non_negative, require_positive


def simulate_box_width(
    distance_m: float,
    real_width_m: float,
    focal_px: float,
    noise_px: float = 0.0,
    rng: np.random.Generator | None = None,
    quantise: bool = False,
) -> float:
    """Simulate a pinhole bounding-box width in pixels for a vehicle at a known distance.

    Computes w = f * W / D, adds zero-mean Gaussian noise with standard deviation
    ``noise_px`` pixels, and optionally rounds to the nearest whole pixel.

    Parameters
    ----------
    distance_m : float
        True distance to the vehicle in metres (must be > 0).
    real_width_m : float
        True real-world vehicle width in metres (must be > 0).
    focal_px : float
        Camera focal length in pixels (must be > 0).
    noise_px : float, optional
        Standard deviation of additive Gaussian width noise in pixels (must be >= 0).
        Defaults to 0.0.
    rng : numpy.random.Generator or None, optional
        Random number generator used when ``noise_px > 0``. If None, a default
        generator is created.
    quantise : bool, optional
        If True, round the resulting width to the nearest whole pixel. Defaults to False.

    Returns
    -------
    float
        Simulated bounding-box width in pixels.

    Raises
    ------
    ValueError
        If distance_m, real_width_m, or focal_px is non-positive, if noise_px is
        negative, or if any input is non-finite.
    """
    d = require_positive(distance_m, "distance_m")
    real_w = require_positive(real_width_m, "real_width_m")
    f = require_positive(focal_px, "focal_px")
    sigma_w = require_non_negative(noise_px, "noise_px")

    width_px = float(f * real_w / d)
    if sigma_w > 0.0:
        generator = rng if rng is not None else np.random.default_rng()
        width_px = float(width_px + generator.normal(0.0, sigma_w))
    if quantise:
        width_px = float(np.round(width_px))
    return width_px
