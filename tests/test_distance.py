"""Unit tests for monocular distance estimation and synthetic pinhole simulation."""

from __future__ import annotations

import numpy as np
import pytest

from overtake.distance.simulate import simulate_box_width
from overtake.distance.width_distance import (
    distance_from_width,
    distance_sigma,
    focal_length_px,
)


def test_focal_length_px_1080p_70deg() -> None:
    """1. focal_length_px(1920, 70.0) is within 1 pixel of 1371."""
    f = focal_length_px(1920, 70.0)
    assert abs(f - 1371.0) <= 1.0


@pytest.mark.parametrize("distance_m", [10.0, 50.0, 150.0])
def test_noiseless_round_trip(distance_m: float) -> None:
    """2. Noiseless round trip recovers D with relative error below 1e-9."""
    real_width_m = 1.8
    focal_px = 1371.0
    box_width_px = simulate_box_width(
        distance_m=distance_m,
        real_width_m=real_width_m,
        focal_px=focal_px,
        noise_px=0.0,
        quantise=False,
    )
    recovered_m = distance_from_width(box_width_px, real_width_m, focal_px)
    rel_err = abs(recovered_m - distance_m) / distance_m
    assert rel_err < 1e-9


def test_one_pixel_error_at_100m() -> None:
    """3. +1 px gives ~3.9% low and -1 px gives ~4.2% high (tolerance 0.3 pp)."""
    distance_m = 100.0
    real_width_m = 1.8
    focal_px = 1371.0
    true_w = simulate_box_width(distance_m, real_width_m, focal_px)

    d_plus = distance_from_width(true_w + 1.0, real_width_m, focal_px)
    d_minus = distance_from_width(true_w - 1.0, real_width_m, focal_px)

    pct_low = (distance_m - d_plus) / distance_m * 100.0
    pct_high = (d_minus - distance_m) / distance_m * 100.0

    assert abs(pct_low - 3.9) <= 0.3
    assert abs(pct_high - 4.2) <= 0.3


def test_distance_sigma_matches_monte_carlo() -> None:
    """4. distance_sigma agrees within 10% with a 20,000-sample Monte Carlo estimate."""
    distance_m = 100.0
    real_width_m = 1.8
    focal_px = 1371.0
    noise_px = 0.5
    n_samples = 20_000
    rng = np.random.default_rng(12345)

    estimates = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        w = simulate_box_width(
            distance_m=distance_m,
            real_width_m=real_width_m,
            focal_px=focal_px,
            noise_px=noise_px,
            rng=rng,
            quantise=False,
        )
        estimates[i] = distance_from_width(w, real_width_m, focal_px)

    mc_sigma = float(np.std(estimates, ddof=1))
    analytic_sigma = distance_sigma(distance_m, noise_px, real_width_m, focal_px)

    rel_diff = abs(analytic_sigma - mc_sigma) / mc_sigma
    assert rel_diff <= 0.10


def test_distance_sigma_quadratic_scaling() -> None:
    """5. distance_sigma at 200 m is about 4 times that at 100 m (tolerance 1%)."""
    real_width_m = 1.8
    focal_px = 1371.0
    noise_px = 0.5

    sigma_100 = distance_sigma(100.0, noise_px, real_width_m, focal_px)
    sigma_200 = distance_sigma(200.0, noise_px, real_width_m, focal_px)

    ratio = sigma_200 / sigma_100
    assert abs(ratio - 4.0) / 4.0 <= 0.01


def test_simulate_box_width_quantise() -> None:
    """Quantisation rounds the simulated width to the nearest whole pixel."""
    w_exact = simulate_box_width(100.0, 1.8, 1371.0, quantise=False)
    w_quant = simulate_box_width(100.0, 1.8, 1371.0, quantise=True)
    assert w_quant == float(np.round(w_exact))
    assert w_quant.is_integer()


@pytest.mark.parametrize(
    "image_width_px,hfov_deg",
    [
        (0.0, 70.0),
        (-1920.0, 70.0),
        (1920.0, 0.0),
        (1920.0, -30.0),
        (1920.0, 180.0),
        (1920.0, 200.0),
        (np.nan, 70.0),
        (1920.0, np.inf),
    ],
)
def test_focal_length_px_invalid_inputs(image_width_px: float, hfov_deg: float) -> None:
    """6a. Invalid inputs to focal_length_px raise ValueError."""
    with pytest.raises(ValueError):
        focal_length_px(image_width_px, hfov_deg)


@pytest.mark.parametrize(
    "box_width_px,real_width_m,focal_px",
    [
        (0.0, 1.8, 1371.0),
        (-5.0, 1.8, 1371.0),
        (25.0, 0.0, 1371.0),
        (25.0, -1.8, 1371.0),
        (25.0, 1.8, 0.0),
        (25.0, 1.8, -1371.0),
        (np.nan, 1.8, 1371.0),
        (25.0, np.inf, 1371.0),
    ],
)
def test_distance_from_width_invalid_inputs(
    box_width_px: float,
    real_width_m: float,
    focal_px: float,
) -> None:
    """6b. Invalid inputs to distance_from_width raise ValueError."""
    with pytest.raises(ValueError):
        distance_from_width(box_width_px, real_width_m, focal_px)


@pytest.mark.parametrize(
    "distance_m,box_width_sigma_px,real_width_m,focal_px",
    [
        (0.0, 0.5, 1.8, 1371.0),
        (-100.0, 0.5, 1.8, 1371.0),
        (100.0, -0.5, 1.8, 1371.0),
        (100.0, 0.5, 0.0, 1371.0),
        (100.0, 0.5, -1.8, 1371.0),
        (100.0, 0.5, 1.8, 0.0),
        (100.0, 0.5, 1.8, -1371.0),
        (100.0, np.nan, 1.8, 1371.0),
    ],
)
def test_distance_sigma_invalid_inputs(
    distance_m: float,
    box_width_sigma_px: float,
    real_width_m: float,
    focal_px: float,
) -> None:
    """6c. Invalid inputs to distance_sigma raise ValueError."""
    with pytest.raises(ValueError):
        distance_sigma(distance_m, box_width_sigma_px, real_width_m, focal_px)


@pytest.mark.parametrize(
    "distance_m,real_width_m,focal_px,noise_px",
    [
        (0.0, 1.8, 1371.0, 0.0),
        (-50.0, 1.8, 1371.0, 0.0),
        (50.0, 0.0, 1371.0, 0.0),
        (50.0, -1.8, 1371.0, 0.0),
        (50.0, 1.8, 0.0, 0.0),
        (50.0, 1.8, -1371.0, 0.0),
        (50.0, 1.8, 1371.0, -0.1),
        (50.0, 1.8, 1371.0, np.inf),
    ],
)
def test_simulate_box_width_invalid_inputs(
    distance_m: float,
    real_width_m: float,
    focal_px: float,
    noise_px: float,
) -> None:
    """6d. Invalid inputs to simulate_box_width raise ValueError."""
    with pytest.raises(ValueError):
        simulate_box_width(distance_m, real_width_m, focal_px, noise_px=noise_px)
