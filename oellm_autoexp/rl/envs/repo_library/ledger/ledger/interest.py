"""Interest helpers (amounts in cents, rates in percent per year)."""


def compound(cents, rate_percent, years, periods_per_year=1):
    """Balance after compounding, rounded to whole cents."""
    if years < 0 or periods_per_year < 1:
        raise ValueError("invalid compounding parameters")
    rate = rate_percent / 100 / periods_per_year
    return round(cents * (1 + rate) ** (years * periods_per_year))


def monthly_payment(principal_cents, rate_percent, months):
    """Annuity payment per month in cents (rounded up); a 0 % loan is split evenly (rounded up)."""
    if months <= 0:
        raise ValueError("months must be positive")
    if rate_percent == 0:
        return -(-principal_cents // months)
    r = rate_percent / 100 / 12
    payment = principal_cents * r / (1 - (1 + r) ** -months)
    return int(-(-payment // 1))
