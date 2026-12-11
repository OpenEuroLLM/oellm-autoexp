from intervals import merge, overlaps, total_length


def test_merge_simple():
    assert merge([(1, 3), (6, 8), (2, 4)]) == [(1, 4), (6, 8)]


def test_overlaps():
    assert overlaps((1, 5), (5, 9))
    assert not overlaps((1, 2), (4, 5))


def test_total_length():
    assert total_length([(1, 3), (10, 10)]) == 4
