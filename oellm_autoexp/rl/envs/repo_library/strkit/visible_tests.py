from strkit import caesar, is_palindrome, to_roman


def test_roman():
    assert to_roman(14) == "XIV"


def test_caesar():
    assert caesar("abc", 1) == "bcd"


def test_palindrome():
    assert is_palindrome("Racecar")
