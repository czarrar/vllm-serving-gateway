import pytest

from control import routing


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FirstChoice:
    """Stands in for routing.RNG: always takes the first (least-loaded) candidate,
    and remembers what it was offered."""

    def __init__(self):
        self.offered = []

    def choice(self, seq):
        self.offered.append(list(seq))
        return seq[0]


@pytest.fixture(autouse=True)
def fixed_tie_break(monkeypatch):
    """Near ties are random in the gateway; tests pin them so results repeat."""
    rng = FirstChoice()
    monkeypatch.setattr(routing, "RNG", rng)
    return rng
