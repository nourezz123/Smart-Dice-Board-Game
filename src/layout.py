"""Board grid geometry shared by the plots and the Streamlit app (no plotting imports)."""

from __future__ import annotations


def board_cols(n: int) -> int:
    """Columns used when drawing an n-square board (Board 1 = 6 wide, others 10 wide)."""
    return 6 if n == 30 else 10


def board_rows(n: int) -> int:
    """Number of rows needed to draw n squares."""
    cols = board_cols(n)
    return -(-n // cols)


def square_xy(square: int, n: int) -> tuple[int, int]:
    """Grid (col, row) of a 1-based square: square 1 at the bottom-left, rows zigzag.

    Row 0 is the bottom row and runs left to right; row 1 runs right to left; and so on.
    """
    if not 1 <= square <= n:
        raise ValueError(f"square {square} outside 1..{n}")
    cols = board_cols(n)
    row, k = divmod(square - 1, cols)
    col = k if row % 2 == 0 else cols - 1 - k
    return col, row
