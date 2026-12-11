"""Gregorian calendar helpers on (year, month, day) tuples."""

DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def is_leap_year(year):
    """Gregorian leap year rule."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year, month):
    if not 1 <= month <= 12:
        raise ValueError(f"invalid month {month}")
    if month == 2 and is_leap_year(year):
        return 29
    return DAYS[month - 1]


def parse_iso(text):
    """'YYYY-MM-DD' -> (year, month, day); raises ValueError for invalid dates."""
    parts = text.strip().split("-")
    if len(parts) != 3:
        raise ValueError(f"not an ISO date: {text!r}")
    year, month, day = (int(p) for p in parts)
    if not 1 <= day <= days_in_month(year, month):
        raise ValueError(f"invalid day in {text!r}")
    return year, month, day


def day_of_year(year, month, day):
    """1 for January 1st."""
    return sum(days_in_month(year, m) for m in range(1, month)) + day


def add_days(date, n):
    """The date n days later (n may be negative)."""
    year, month, day = date
    day += n
    while day > days_in_month(year, month):
        day -= days_in_month(year, month)
        month += 1
        if month > 12:
            month = 1
            year += 1
    while day < 1:
        month -= 1
        if month < 1:
            month = 12
            year -= 1
        day += days_in_month(year, month)
    return year, month, day


def weekday(year, month, day):
    """Name of the weekday (Zeller's congruence)."""
    if month < 3:
        month += 12
        year -= 1
    k, j = year % 100, year // 100
    h = (day + 13 * (month + 1) // 5 + k + k // 4 + j // 4 + 5 * j) % 7
    return WEEKDAYS[(h + 5) % 7]
