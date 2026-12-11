from matrixkit import determinant, identity, matmul, shape, trace, transpose


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_shape_and_errors():
    """shape([[1, 2, 3]]) is (1, 3); ragged and empty matrices raise ValueError."""
    assert shape([[1, 2, 3]]) == (1, 3)
    assert raises(ValueError, shape, [[1, 2], [3]])
    assert raises(ValueError, shape, [])


def test_identity_sizes():
    """identity(1) is [[1]] and identity(3) has ones on the diagonal; identity(0) raises ValueError."""
    assert identity(1) == [[1]]
    assert identity(3) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert raises(ValueError, identity, 0)


def test_transpose_rectangular():
    """transpose of a 2x3 matrix is 3x2."""
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]


def test_matmul_rectangular():
    """matmul of 2x3 by 3x1 gives a 2x1 matrix."""
    assert matmul([[1, 2, 3], [4, 5, 6]], [[1], [0], [2]]) == [[7], [16]]


def test_matmul_shape_mismatch():
    """matmul raises ValueError when inner dimensions differ."""
    assert raises(ValueError, matmul, [[1, 2]], [[1, 2]])


def test_matmul_general():
    """[[1, 2], [3, 4]] times [[5, 6], [7, 8]] is [[19, 22], [43, 50]]."""
    assert matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]


def test_trace():
    """trace([[1, 2], [3, 4]]) is 5; a non-square matrix raises ValueError."""
    assert trace([[1, 2], [3, 4]]) == 5
    assert raises(ValueError, trace, [[1, 2, 3], [4, 5, 6]])


def test_determinant_small():
    """determinant([[7]]) is 7 and determinant([[1, 2], [3, 4]]) is -2."""
    assert determinant([[7]]) == 7
    assert determinant([[1, 2], [3, 4]]) == -2


def test_determinant_3x3():
    """determinant([[2, 0, 1], [1, 3, 2], [1, 1, 2]]) is 6."""
    assert determinant([[2, 0, 1], [1, 3, 2], [1, 1, 2]]) == 6


def test_determinant_4x4():
    """determinant of a 4x4 upper-triangular matrix is the product of its diagonal (24)."""
    m = [[1, 5, 7, 9], [0, 2, 3, 4], [0, 0, 3, 8], [0, 0, 0, 4]]
    assert determinant(m) == 24


def test_determinant_non_square():
    """determinant of a non-square matrix raises ValueError."""
    assert raises(ValueError, determinant, [[1, 2]])
