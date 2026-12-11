"""In-memory inventory of items with quantities and unit prices."""


class OutOfStock(Exception):
    """Raised when removing more units than are in stock."""


class Inventory:
    def __init__(self):
        self._items = {}

    def add(self, name, quantity, unit_price=None):
        """Add units of an item; the first add of an item must give its unit price."""
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if name not in self._items:
            if unit_price is None:
                raise ValueError(f"unit price needed for new item {name!r}")
            self._items[name] = {"quantity": 0, "unit_price": unit_price}
        elif unit_price is not None:
            self._items[name]["unit_price"] = unit_price
        self._items[name]["quantity"] += quantity

    def remove(self, name, quantity):
        """Remove units; raises OutOfStock if fewer are available. Items at 0 are kept."""
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        have = self.stock(name)
        if quantity > have:
            raise OutOfStock(f"{name}: requested {quantity}, have {have}")
        self._items[name]["quantity"] = have - quantity

    def stock(self, name):
        """Units in stock (0 for unknown items)."""
        item = self._items.get(name)
        return item["quantity"] if item else 0

    def low_stock(self, threshold):
        """Names of items with quantity <= threshold, sorted."""
        return sorted(n for n, item in self._items.items() if item["quantity"] <= threshold)

    def total_value(self):
        """Sum of quantity * unit_price over all items."""
        return sum(item["quantity"] * item["unit_price"] for item in self._items.values())
