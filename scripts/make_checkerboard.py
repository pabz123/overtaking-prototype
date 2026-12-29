"""Generate an exact-scale A4 PDF checkerboard for camera calibration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

A4_SHORT_MM = 210.0
A4_LONG_MM = 297.0
MIN_MARGIN_MM = 10.0
MM_PER_INCH = 25.4


def generate_checkerboard(
    cols: int,
    rows: int,
    square_mm: float,
    out_path: str | Path,
) -> Path:
    """Draw a ``cols x rows`` square checkerboard on an A4 PDF at exact scale.

    Parameters
    ----------
    cols : int
        Number of squares horizontally (inner corners = ``cols - 1``).
    rows : int
        Number of squares vertically (inner corners = ``rows - 1``).
    square_mm : float
        Side length of each square in millimetres (must be > 0).
    out_path : str or pathlib.Path
        Output PDF file path.

    Returns
    -------
    pathlib.Path
        Path to the written PDF file.

    Raises
    ------
    ValueError
        If dimensions are non-positive or the board does not fit on A4 with a
        10 mm margin on every side.
    """
    if cols < 2 or rows < 2:
        raise ValueError(f"cols and rows must each be at least 2 squares, got {cols}x{rows}")
    if square_mm <= 0.0:
        raise ValueError(f"square_mm must be positive, got {square_mm}")

    board_w_mm = cols * square_mm
    board_h_mm = rows * square_mm

    # Pick landscape A4 when board is at least as wide as tall, else portrait A4.
    if board_w_mm >= board_h_mm:
        page_w_mm, page_h_mm = A4_LONG_MM, A4_SHORT_MM
    else:
        page_w_mm, page_h_mm = A4_SHORT_MM, A4_LONG_MM

    max_w_mm = page_w_mm - 2.0 * MIN_MARGIN_MM
    max_h_mm = page_h_mm - 2.0 * MIN_MARGIN_MM
    if board_w_mm > max_w_mm or board_h_mm > max_h_mm:
        raise ValueError(
            f"Checkerboard ({board_w_mm:.1f} x {board_h_mm:.1f} mm) does not fit on "
            f"A4 ({page_w_mm:.0f} x {page_h_mm:.0f} mm) with a {MIN_MARGIN_MM:.0f} mm margin "
            f"(maximum board size: {max_w_mm:.1f} x {max_h_mm:.1f} mm)."
        )

    x0_mm = (page_w_mm - board_w_mm) / 2.0
    y0_mm = (page_h_mm - board_h_mm) / 2.0

    fig = plt.figure(figsize=(page_w_mm / MM_PER_INCH, page_h_mm / MM_PER_INCH))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, page_w_mm)
    ax.set_ylim(0.0, page_h_mm)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                ax.add_patch(
                    Rectangle(
                        (x0_mm + c * square_mm, y0_mm + r * square_mm),
                        square_mm,
                        square_mm,
                        facecolor="black",
                        edgecolor="none",
                    )
                )

    square_label = f"{square_mm:g}"
    text_y_mm = max(3.0, y0_mm - 5.5)
    ax.text(
        page_w_mm / 2.0,
        text_y_mm,
        f"Print at 100% / actual size. Squares = {square_label} mm.",
        ha="center",
        va="top",
        fontsize=10,
        color="black",
    )

    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, format="pdf")
    plt.close(fig)
    return destination


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for checkerboard generation."""
    parser = argparse.ArgumentParser(
        description="Draw an exact-scale A4 PDF calibration checkerboard."
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=10,
        help="Number of squares horizontally (default: 10; inner corners = cols - 1).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=7,
        help="Number of squares vertically (default: 7; inner corners = rows - 1).",
    )
    parser.add_argument(
        "--square-mm",
        type=float,
        default=25.0,
        help="Square side length in millimetres (default: 25).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output PDF file path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for generating a calibration checkerboard PDF."""
    args = build_parser().parse_args(argv)
    try:
        out_path = generate_checkerboard(
            cols=args.cols,
            rows=args.rows,
            square_mm=args.square_mm,
            out_path=args.out,
        )
    except ValueError as exc:
        print(f"WARNING: {exc}", file=sys.stderr)
        return 1

    print(
        f"Saved {args.cols}x{args.rows} checkerboard "
        f"(inner corners: {args.cols - 1}x{args.rows - 1}, "
        f"square size: {args.square_mm:g} mm) to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
