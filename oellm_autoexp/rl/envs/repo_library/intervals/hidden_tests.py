from intervals import contains, insert, merge, overlaps, total_length
from intervals.core import validate


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_merge_empty():
    """merge([]) returns an empty list."""
    assert merge([]) == []


def test_merge_touching():
    """merge joins intervals that touch: [(1, 3), (4, 6)] becomes [(1, 6)]."""
    assert merge([(1, 3), (4, 6)]) == [(1, 6)]


def test_merge_gap_of_one_point():
    """merge keeps intervals with a one-point gap apart: [(1, 3), (5, 6)] stays two intervals."""
    assert merge([(5, 6), (1, 3)]) == [(1, 3), (5, 6)]


def test_merge_nested():
    """merge of a nested interval keeps the outer end: [(1, 10), (2, 3)] becomes [(1, 10)]."""
    assert merge([(1, 10), (2, 3)]) == [(1, 10)]


def test_merge_unsorted_many():
    """merge sorts its input: [(8, 9), (1, 2), (3, 4), (20, 25)] becomes [(1, 4), (8, 9), (20, 25)]."""
    assert merge([(8, 9), (1, 2), (3, 4), (20, 25)]) == [(1, 4), (8, 9), (20, 25)]


def test_overlap_single_point():
    """overlaps((1, 5), (5, 9)) is True (they share point 5), in both argument orders."""
    assert overlaps((1, 5), (5, 9)) and overlaps((5, 9), (1, 5))


def test_no_overlap_adjacent():
    """overlaps((1, 4), (5, 9)) is False: adjacent intervals share no point."""
    assert not overlaps((1, 4), (5, 9)) and not overlaps((5, 9), (1, 4))


def test_overlap_containment():
    """overlaps is True when one interval contains the other."""
    assert overlaps((1, 10), (3, 4)) and overlaps((3, 4), (1, 10))


def test_validate_rejects_reversed():
    """validate((5, 1)) raises ValueError; validate((2, 2)) returns (2, 2)."""
    assert raises(ValueError, validate, (5, 1))
    assert validate((2, 2)) == (2, 2)


def test_total_length_overlapping():
    """total_length counts each covered integer once: [(1, 5), (3, 7)] covers 7 points."""
    assert total_length([(1, 5), (3, 7)]) == 7


def test_total_length_single_points():
    """total_length([(4, 4), (9, 9)]) is 2."""
    assert total_length([(4, 4), (9, 9)]) == 2


def test_contains_bounds():
    """contains is inclusive at both ends: contains([(2, 4)], 2) and contains([(2, 4)], 4) are True."""
    assert contains([(2, 4)], 2) and contains([(2, 4)], 4)
    assert not contains([(2, 4)], 5) and not contains([(2, 4)], 1)


def test_contains_empty():
    """contains([], 3) is False."""
    assert contains([], 3) is False


def test_insert_bridges_gap():
    """insert([(1, 2), (6, 8)], (3, 5)) returns [(1, 8)]."""
    assert insert([(1, 2), (6, 8)], (3, 5)) == [(1, 8)]


def test_insert_rejects_invalid():
    """insert raises ValueError for a reversed interval."""
    assert raises(ValueError, insert, [(1, 2)], (4, 3))
