from datekit import add_days, day_of_year, days_in_month, is_leap_year, parse_iso, weekday


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_leap_century_rules():
    """1900 is not a leap year, 2000 is, 2100 is not."""
    assert not is_leap_year(1900) and is_leap_year(2000) and not is_leap_year(2100)


def test_february():
    """February has 29 days in 2024 and 28 in 2023."""
    assert days_in_month(2024, 2) == 29 and days_in_month(2023, 2) == 28


def test_december_and_invalid_month():
    """December has 31 days; month 0 and 13 raise ValueError."""
    assert days_in_month(2023, 12) == 31
    assert raises(ValueError, days_in_month, 2023, 13)
    assert raises(ValueError, days_in_month, 2023, 0)


def test_parse_iso():
    """parse_iso("2024-02-29") is (2024, 2, 29) and tolerates surrounding spaces."""
    assert parse_iso(" 2024-02-29 ") == (2024, 2, 29)


def test_parse_iso_invalid_day():
    """parse_iso rejects 2023-02-29 and day 0 with ValueError."""
    assert raises(ValueError, parse_iso, "2023-02-29")
    assert raises(ValueError, parse_iso, "2023-01-00")


def test_parse_iso_last_day():
    """parse_iso accepts the last day of a month: 2023-01-31."""
    assert parse_iso("2023-01-31") == (2023, 1, 31)


def test_day_of_year():
    """day_of_year: Jan 1 is 1, Dec 31 2024 is 366, Mar 1 2023 is 60."""
    assert day_of_year(2023, 1, 1) == 1
    assert day_of_year(2024, 12, 31) == 366
    assert day_of_year(2023, 3, 1) == 60


def test_add_days_month_end():
    """add_days((2023, 1, 31), 1) is (2023, 2, 1)."""
    assert add_days((2023, 1, 31), 1) == (2023, 2, 1)


def test_add_days_year_end():
    """add_days((2023, 12, 31), 1) is (2024, 1, 1)."""
    assert add_days((2023, 12, 31), 1) == (2024, 1, 1)


def test_add_days_leap():
    """add_days((2024, 2, 28), 1) is (2024, 2, 29), and one more day gives March 1st."""
    assert add_days((2024, 2, 28), 1) == (2024, 2, 29)
    assert add_days((2024, 2, 28), 2) == (2024, 3, 1)


def test_add_days_negative():
    """add_days((2024, 1, 1), -1) is (2023, 12, 31); add_days((2024, 3, 1), -1) is (2024, 2, 29)."""
    assert add_days((2024, 1, 1), -1) == (2023, 12, 31)
    assert add_days((2024, 3, 1), -1) == (2024, 2, 29)


def test_add_days_long():
    """add_days((2023, 1, 1), 365) is (2024, 1, 1) and 0 days is the same date."""
    assert add_days((2023, 1, 1), 365) == (2024, 1, 1)
    assert add_days((2023, 5, 17), 0) == (2023, 5, 17)


def test_weekday():
    """weekday(2024, 1, 1) is Monday, weekday(2000, 2, 29) is Tuesday, weekday(2023, 12, 31) is Sunday."""
    assert weekday(2024, 1, 1) == "Monday"
    assert weekday(2000, 2, 29) == "Tuesday"
    assert weekday(2023, 12, 31) == "Sunday"
