from inventory import Inventory, OutOfStock, apply_discount, bulk_price


def raises(exc, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc:
        return True
    return False


def test_add_accumulates_and_updates_price():
    """Adding an existing item adds units and a new unit price replaces the old one."""
    inv = Inventory()
    inv.add("pen", 5, 1.0)
    inv.add("pen", 3, 2.0)
    assert inv.stock("pen") == 8 and inv.total_value() == 16.0


def test_add_new_item_needs_price():
    """Adding a new item without a unit price raises ValueError."""
    assert raises(ValueError, Inventory().add, "cup", 1)


def test_add_rejects_non_positive():
    """add with quantity 0 or negative raises ValueError."""
    inv = Inventory()
    assert raises(ValueError, inv.add, "pen", 0, 1.0)
    assert raises(ValueError, inv.add, "pen", -2, 1.0)


def test_remove_exact_stock():
    """Removing exactly the stock leaves 0 units and keeps the item."""
    inv = Inventory()
    inv.add("pen", 4, 1.0)
    inv.remove("pen", 4)
    assert inv.stock("pen") == 0 and inv.low_stock(0) == ["pen"]


def test_remove_too_many():
    """Removing more than the stock raises OutOfStock and leaves the stock unchanged."""
    inv = Inventory()
    inv.add("pen", 2, 1.0)
    assert raises(OutOfStock, inv.remove, "pen", 3)
    assert inv.stock("pen") == 2


def test_remove_unknown_item():
    """Removing an unknown item raises OutOfStock."""
    assert raises(OutOfStock, Inventory().remove, "ghost", 1)


def test_stock_unknown_is_zero():
    """stock of an unknown item is 0."""
    assert Inventory().stock("nothing") == 0


def test_low_stock_threshold_inclusive():
    """low_stock(threshold) includes items whose quantity equals the threshold, sorted by name."""
    inv = Inventory()
    inv.add("b", 3, 1.0)
    inv.add("a", 3, 1.0)
    inv.add("c", 9, 1.0)
    assert inv.low_stock(3) == ["a", "b"]


def test_total_value():
    """total_value sums quantity * unit_price."""
    inv = Inventory()
    inv.add("a", 2, 1.25)
    inv.add("b", 1, 10.0)
    assert inv.total_value() == 12.5


def test_discount_bounds():
    """apply_discount accepts 0 and 100 percent and rejects 101 and -1."""
    assert apply_discount(10.0, 0) == 10.0 and apply_discount(10.0, 100) == 0.0
    assert raises(ValueError, apply_discount, 10.0, 101)
    assert raises(ValueError, apply_discount, 10.0, -1)


def test_discount_rounding():
    """apply_discount rounds to cents: 9.99 with 33 percent -> 6.69."""
    assert apply_discount(9.99, 33) == 6.69


def test_bulk_tier_boundaries():
    """bulk_price applies 5 % from 10 units, 10 % from 50 and 15 % from 100 units."""
    assert bulk_price(1.0, 9) == 9.0
    assert bulk_price(1.0, 10) == 9.5
    assert bulk_price(1.0, 50) == 45.0
    assert bulk_price(1.0, 100) == 85.0


def test_bulk_zero_and_negative():
    """bulk_price of 0 units is 0.0; a negative quantity raises ValueError."""
    assert bulk_price(3.0, 0) == 0.0
    assert raises(ValueError, bulk_price, 3.0, -1)
