from ledger import Account, InsufficientFunds, compound, monthly_payment, transfer


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_open_validation():
    """Account rejects a negative opening balance or overdraft with ValueError."""
    assert raises(ValueError, Account, "x", -1)
    assert raises(ValueError, Account, "x", 0, -5)


def test_withdraw_to_zero():
    """Withdrawing the whole balance (no overdraft) is allowed and leaves 0."""
    a = Account("a", 500)
    a.withdraw(500)
    assert a.balance == 0


def test_withdraw_too_much():
    """Withdrawing more than balance + overdraft raises InsufficientFunds and changes nothing."""
    a = Account("a", 100, overdraft=50)
    assert raises(InsufficientFunds, a.withdraw, 151)
    assert a.balance == 100 and len(a.history) == 1


def test_overdraft_limit_exact():
    """With overdraft 50 the balance may reach exactly -50."""
    a = Account("a", 100, overdraft=50)
    a.withdraw(150)
    assert a.balance == -50


def test_non_positive_amounts():
    """deposit / withdraw of 0 or negative cents raise ValueError."""
    a = Account("a", 100)
    assert raises(ValueError, a.deposit, 0)
    assert raises(ValueError, a.withdraw, -3)


def test_statement():
    """statement lists the running balance after open, each deposit and each withdrawal."""
    a = Account("a", 100)
    a.deposit(50)
    a.withdraw(30)
    assert a.statement() == [100, 150, 120]


def test_transfer_insufficient_changes_nothing():
    """A transfer the source cannot pay raises InsufficientFunds and leaves both balances."""
    a, b = Account("a", 100), Account("b", 0)
    assert raises(InsufficientFunds, transfer, a, b, 101)
    assert (a.balance, b.balance) == (100, 0)


def test_transfer_same_account():
    """Transferring to the same account raises ValueError."""
    a = Account("a", 100)
    assert raises(ValueError, transfer, a, a, 10)


def test_compound_periods():
    """compound(10000, 12, 1, 12) is 11268 cents (monthly compounding)."""
    assert compound(10000, 12, 1, 12) == 11268


def test_compound_zero_years_and_invalid():
    """compound over 0 years returns the amount; negative years raise ValueError."""
    assert compound(12345, 7, 0) == 12345
    assert raises(ValueError, compound, 100, 5, -1)


def test_monthly_payment():
    """monthly_payment(1_000_000, 6, 12) is 86067 cents."""
    assert monthly_payment(1_000_000, 6, 12) == 86067


def test_monthly_payment_zero_rate():
    """A 0 % loan of 1000 cents over 3 months costs 334 per month (rounded up)."""
    assert monthly_payment(1000, 0, 3) == 334


def test_monthly_payment_invalid():
    """monthly_payment with 0 months raises ValueError."""
    assert raises(ValueError, monthly_payment, 1000, 5, 0)
