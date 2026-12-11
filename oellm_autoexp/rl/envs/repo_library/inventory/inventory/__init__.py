"""A small stock-keeping library."""

from .pricing import apply_discount, bulk_price
from .store import Inventory, OutOfStock

__all__ = ["Inventory", "OutOfStock", "apply_discount", "bulk_price"]
