"""Accounts hold integer cents; every change is recorded in the history."""


class InsufficientFunds(Exception):
    pass


class Account:
    def __init__(self, owner, balance=0, overdraft=0):
        if balance < 0 or overdraft < 0:
            raise ValueError("balance and overdraft must be >= 0")
        self.owner = owner
        self.balance = balance
        self.overdraft = overdraft
        self.history = [("open", balance)]

    def deposit(self, cents):
        if cents <= 0:
            raise ValueError("deposit must be positive")
        self.balance += cents
        self.history.append(("deposit", cents))

    def withdraw(self, cents):
        """Withdraw; the balance may go down to -overdraft but not below."""
        if cents <= 0:
            raise ValueError("withdrawal must be positive")
        if self.balance - cents < -self.overdraft:
            raise InsufficientFunds(f"{self.owner}: cannot withdraw {cents}")
        self.balance -= cents
        self.history.append(("withdraw", cents))

    def statement(self):
        """Running balances after each history entry."""
        running, out = 0, []
        for kind, cents in self.history:
            running += -cents if kind == "withdraw" else cents
            out.append(running)
        return out


def transfer(source, target, cents):
    """Move cents from source to target; nothing changes if the source cannot pay."""
    if source is target:
        raise ValueError("cannot transfer to the same account")
    source.withdraw(cents)
    target.deposit(cents)
