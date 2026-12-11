from ledger import Account, compound, transfer


def test_deposit_withdraw():
    a = Account("ann", 1000)
    a.deposit(500)
    a.withdraw(300)
    assert a.balance == 1200


def test_transfer():
    a, b = Account("a", 1000), Account("b")
    transfer(a, b, 400)
    assert (a.balance, b.balance) == (600, 400)


def test_compound_one_year():
    assert compound(10000, 5, 1) == 10500
