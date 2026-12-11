"""Price helpers."""

BULK_TIERS = [(100, 0.15), (50, 0.10), (10, 0.05)]  # (minimum quantity, discount)


def apply_discount(price, percent):
    """Price after a percentage discount, rounded to cents; percent must be within 0..100."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return round(price * (100 - percent) / 100, 2)


def bulk_price(unit_price, quantity):
    """Total price for a quantity with the best bulk tier discount applied (rounded to cents)."""
    if quantity < 0:
        raise ValueError("quantity must be >= 0")
    discount = 0.0
    for minimum, tier_discount in BULK_TIERS:
        if quantity >= minimum:
            discount = tier_discount
            break
    return round(unit_price * quantity * (1 - discount), 2)
