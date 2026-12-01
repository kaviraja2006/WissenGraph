"""Usage limits that protect the server's default key.

Counters live in memory and cover one server process; they reset on restart. Also set a
spending limit in the provider's dashboard.
"""

import time
from collections import defaultdict, deque
from collections.abc import Callable

WINDOW_SECONDS = 60
PRUNE_AT = 10_000  # tracked clients before empty entries are dropped


class LimitExceeded(Exception):
    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = max(1, retry_after)


class UsageLimiter:
    def __init__(
        self,
        per_minute: int,
        daily_total: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._per_minute = per_minute
        self._daily_total = daily_total
        self._clock = clock
        self._recent: dict[str, deque[float]] = defaultdict(deque)
        self._day = self._today()
        self._used_today = 0

    def _today(self) -> int:
        return int(self._clock() // 86400)

    def acquire(self, client_id: str, uses_default_key: bool = True) -> None:
        """Count one request or raise LimitExceeded. Nothing is counted on refusal.

        The per-minute limit covers every request, since embeddings always use the
        server's key. The daily total covers only answers written with the default key.
        """
        now = self._clock()
        if self._today() != self._day:
            self._day, self._used_today = self._today(), 0

        window = self._recent[client_id]
        while window and now - window[0] >= WINDOW_SECONDS:
            window.popleft()
        if len(window) >= self._per_minute:
            wait = int(WINDOW_SECONDS - (now - window[0])) + 1
            raise LimitExceeded(
                f"Too many requests. Please wait {wait} seconds, or add your own API key.",
                wait,
            )
        if uses_default_key and self._used_today >= self._daily_total:
            until_midnight = int((self._day + 1) * 86400 - now)
            raise LimitExceeded(
                "The shared daily limit has been reached. Try again tomorrow, "
                "or add your own API key.",
                until_midnight,
            )

        window.append(now)
        if uses_default_key:
            self._used_today += 1
        if len(self._recent) > PRUNE_AT:
            for key in [k for k, v in self._recent.items() if not v or now - v[-1] >= WINDOW_SECONDS]:
                del self._recent[key]
