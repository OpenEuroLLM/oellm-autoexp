from datekit import add_days, days_in_month, is_leap_year


def test_leap():
    assert is_leap_year(2024) and not is_leap_year(2023)


def test_days_in_month():
    assert days_in_month(2023, 4) == 30


def test_add_days_simple():
    assert add_days((2023, 1, 1), 10) == (2023, 1, 11)
