from strkit import caesar, from_roman, is_palindrome, rle_decode, rle_encode, slugify, to_base, to_roman


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_to_roman_values():
    """to_roman: 4 -> IV, 9 -> IX, 40 -> XL, 1994 -> MCMXCIV, 3999 -> MMMCMXCIX."""
    assert [to_roman(n) for n in (4, 9, 40, 1994, 3999)] == ["IV", "IX", "XL", "MCMXCIV",
                                                             "MMMCMXCIX"]


def test_to_roman_range():
    """to_roman(0) and to_roman(4000) raise ValueError; to_roman(1) is I."""
    assert raises(ValueError, to_roman, 0) and raises(ValueError, to_roman, 4000)
    assert to_roman(1) == "I"


def test_from_roman():
    """from_roman("MCMXCIV") is 1994 and from_roman("xlii") is 42."""
    assert from_roman("MCMXCIV") == 1994 and from_roman("xlii") == 42


def test_roman_roundtrip():
    """from_roman(to_roman(n)) == n for n in 1..3999."""
    assert all(from_roman(to_roman(n)) == n for n in range(1, 4000))


def test_to_base():
    """to_base(255, 16) is "ff", to_base(5, 2) is "101", to_base(0, 7) is "0", to_base(-10, 3) is "-101"."""
    assert to_base(255, 16) == "ff" and to_base(5, 2) == "101"
    assert to_base(0, 7) == "0" and to_base(-10, 3) == "-101"


def test_to_base_limits():
    """to_base accepts bases 2 and 36 (35 -> "z") and rejects 1 and 37."""
    assert to_base(35, 36) == "z" and to_base(2, 2) == "10"
    assert raises(ValueError, to_base, 5, 1) and raises(ValueError, to_base, 5, 37)


def test_caesar_wrap_and_case():
    """caesar wraps around and keeps case: caesar("xyz XYZ", 3) is "abc ABC"."""
    assert caesar("xyz XYZ", 3) == "abc ABC"


def test_caesar_negative_and_other_chars():
    """caesar with a negative shift decodes and leaves punctuation: caesar("b-c!", -1) is "a-b!"."""
    assert caesar("b-c!", -1) == "a-b!"


def test_rle_roundtrip():
    """rle_encode("aaabccddddd") is "a3b1c2d5" and rle_decode inverts it."""
    assert rle_encode("aaabccddddd") == "a3b1c2d5"
    assert rle_decode("a3b1c2d5") == "aaabccddddd"


def test_rle_long_runs_and_empty():
    """Runs longer than 9 use several digits (a12) and the empty string encodes to ""."""
    assert rle_encode("a" * 12) == "a12" and rle_decode("a12b2") == "a" * 12 + "bb"
    assert rle_encode("") == ""


def test_rle_decode_missing_count():
    """rle_decode("ab2") raises ValueError (no count after a)."""
    assert raises(ValueError, rle_decode, "ab2")


def test_palindrome_ignores_punctuation():
    """is_palindrome("A man, a plan, a canal: Panama") is True; "abca" is not a palindrome."""
    assert is_palindrome("A man, a plan, a canal: Panama")
    assert not is_palindrome("abca")


def test_slugify():
    """slugify("Hello, World! 2024") is "hello-world-2024"."""
    assert slugify("Hello, World! 2024") == "hello-world-2024"


def test_slugify_max_length():
    """slugify("one two three", 8) is "one-two" (no trailing dash)."""
    assert slugify("one two three", 8) == "one-two"
