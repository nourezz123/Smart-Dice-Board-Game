"""Board geometry tests (zigzag layout shared by plots and the app)."""

import pytest

from src.boards import get_board
from src.layout import board_cols, board_rows, square_xy


def test_board_cols_and_rows() -> None:
    """Board 1 is 6x5, Boards 2 and 3 are 10 wide."""
    assert (board_cols(30), board_rows(30)) == (6, 5)
    assert (board_cols(50), board_rows(50)) == (10, 5)
    assert (board_cols(100), board_rows(100)) == (10, 10)


def test_square_xy_board1_zigzag() -> None:
    """Square 1 bottom-left; row 0 runs right; row 1 runs left; goal at top."""
    assert square_xy(1, 30) == (0, 0)
    assert square_xy(6, 30) == (5, 0)
    assert square_xy(7, 30) == (5, 1)
    assert square_xy(12, 30) == (0, 1)
    assert square_xy(13, 30) == (0, 2)
    assert square_xy(30, 30) == (5, 4)


@pytest.mark.parametrize("board_id", [1, 2, 3])
def test_square_xy_unique_and_adjacent(board_id: int) -> None:
    """Every square has its own cell and consecutive squares are neighbours."""
    n = get_board(board_id).n
    cells = [square_xy(s, n) for s in range(1, n + 1)]
    assert len(set(cells)) == n
    for (c0, r0), (c1, r1) in zip(cells, cells[1:]):
        assert abs(c0 - c1) + abs(r0 - r1) == 1


def test_square_xy_rejects_out_of_range() -> None:
    """Squares outside 1..n raise."""
    with pytest.raises(ValueError):
        square_xy(0, 30)
    with pytest.raises(ValueError):
        square_xy(31, 30)
