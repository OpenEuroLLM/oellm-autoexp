from inventory import Inventory, apply_discount, bulk_price


def test_add_and_stock():
    inv = Inventory()
    inv.add("pen", 5, 1.5)
    assert inv.stock("pen") == 5


def test_discount():
    assert apply_discount(20.0, 25) == 15.0


def test_bulk_small():
    assert bulk_price(2.0, 3) == 6.0
