import pytest

from app.limits import LimitExceeded, UsageLimiter


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def test_per_minute_limit_is_per_client_and_slides():
    clock = Clock()
    lim = UsageLimiter(per_minute=2, daily_total=100, clock=clock)
    lim.acquire("1.1.1.1")
    lim.acquire("1.1.1.1")
    lim.acquire("2.2.2.2")  # another client is unaffected
    with pytest.raises(LimitExceeded) as err:
        lim.acquire("1.1.1.1")
    assert 1 <= err.value.retry_after <= 61
    assert "own API key" in err.value.message
    clock.now += 61
    lim.acquire("1.1.1.1")


def test_daily_total_counts_all_clients_and_resets_at_midnight():
    clock = Clock(now=86400 * 10 + 100)
    lim = UsageLimiter(per_minute=100, daily_total=2, clock=clock)
    lim.acquire("a")
    lim.acquire("b")
    with pytest.raises(LimitExceeded) as err:
        lim.acquire("c")
    assert err.value.retry_after == 86400 - 100
    clock.now = 86400 * 11 + 1
    lim.acquire("c")


def test_a_refused_request_is_not_counted():
    lim = UsageLimiter(per_minute=1, daily_total=2, clock=Clock())
    lim.acquire("a")
    for _ in range(5):
        with pytest.raises(LimitExceeded):
            lim.acquire("a")
    lim.acquire("b")  # still one daily request left: refusals used none


def test_own_key_requests_skip_the_daily_total_but_keep_the_rate_limit():
    lim = UsageLimiter(per_minute=3, daily_total=0, clock=Clock())
    for _ in range(3):
        lim.acquire("a", uses_default_key=False)
    with pytest.raises(LimitExceeded):
        lim.acquire("a", uses_default_key=False)
    with pytest.raises(LimitExceeded):
        lim.acquire("b", uses_default_key=True)
