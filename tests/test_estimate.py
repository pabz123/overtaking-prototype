"""Unit tests for class-width loading and track-table distance estimation."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from overtake.distance.estimate import add_distance, load_class_widths
from overtake.distance.simulate import simulate_box_width
from overtake.distance.width_distance import distance_sigma

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_add_distance_simulated_unknown_immutability_and_override() -> None:
    """1. Simulated 50 m width recovers 50 m, unknown class -> None, immutable, override works."""
    focal_px = 1371.0
    class_widths = {"car": 1.8, "truck": 2.5, "bus": 2.5, "motorcycle": 0.8}
    sim_w = simulate_box_width(50.0, 1.8, focal_px, noise_px=0.0, quantise=False)

    input_rows = [
        {"frame_idx": 0, "track_id": 1, "class_name": "car", "box_width_px": sim_w},
        {"frame_idx": 1, "track_id": 2, "class_name": "bicycle", "box_width_px": sim_w},
        {"frame_idx": 2, "track_id": 3, "class_name": "car", "box_width_px": 0.0},
        {"frame_idx": 3, "track_id": 4, "class_name": "car", "box_width_px": -5.0},
    ]
    snapshot = copy.deepcopy(input_rows)

    enriched = add_distance(input_rows, focal_px=focal_px, class_widths=class_widths, box_sigma_px=1.0)

    # Input rows must not be mutated
    assert input_rows == snapshot
    assert enriched[0] is not input_rows[0]

    # Row 0: simulated 50 m car recovers 50.0 m within 1e-6
    assert enriched[0]["width_used_m"] == pytest.approx(1.8)
    assert abs(enriched[0]["distance_m"] - 50.0) < 1e-6
    assert enriched[0]["distance_sigma_m"] == pytest.approx(
        distance_sigma(50.0, 1.0, 1.8, focal_px)
    )

    # Row 1: unknown class -> None for all three new keys (never raises)
    assert enriched[1]["width_used_m"] is None
    assert enriched[1]["distance_m"] is None
    assert enriched[1]["distance_sigma_m"] is None

    # Rows 2 & 3: non-positive box_width_px -> None for all three new keys
    for idx in (2, 3):
        assert enriched[idx]["width_used_m"] is None
        assert enriched[idx]["distance_m"] is None
        assert enriched[idx]["distance_sigma_m"] is None

    # width_override_m overrides the class width for every valid row
    overridden = add_distance(
        input_rows,
        focal_px=focal_px,
        class_widths=class_widths,
        box_sigma_px=1.0,
        width_override_m=2.0,
    )
    assert overridden[0]["width_used_m"] == pytest.approx(2.0)
    assert overridden[0]["distance_m"] == pytest.approx(50.0 * (2.0 / 1.8))
    # Even the unknown class gets distance when width_override_m is explicitly supplied
    assert overridden[1]["width_used_m"] == pytest.approx(2.0)
    assert overridden[1]["distance_m"] == pytest.approx(50.0 * (2.0 / 1.8))
    # Non-positive box widths still get None
    assert overridden[2]["distance_m"] is None


def test_load_class_widths_valid_and_invalid(tmp_path: Path) -> None:
    """load_class_widths reads config/classes.yaml and rejects non-mappings or bad widths."""
    widths = load_class_widths(REPO_ROOT / "config" / "classes.yaml")
    assert widths["car"] == pytest.approx(1.8)
    assert widths["truck"] == pytest.approx(2.5)
    assert widths["bus"] == pytest.approx(2.5)
    assert widths["motorcycle"] == pytest.approx(0.8)

    bad_list = tmp_path / "list.yaml"
    bad_list.write_text("- 1.8\n- 2.5\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_class_widths(bad_list)

    bad_zero = tmp_path / "zero.yaml"
    bad_zero.write_text("car: 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_class_widths(bad_zero)

    bad_neg = tmp_path / "neg.yaml"
    bad_neg.write_text("car: -1.8\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_class_widths(bad_neg)
