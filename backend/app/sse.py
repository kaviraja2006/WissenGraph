"""Server-sent event formatting and keepalives."""

import asyncio
import json
from collections.abc import AsyncIterator

KEEPALIVE = ": keepalive\n\n"  # a comment line: ignored by EventSource and our stream reader


def format_event(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return "event: " + event + "\n" + "data: " + payload + "\n\n"


async def sse_stream(
    events: AsyncIterator[tuple[str, dict]], keepalive_seconds: float
) -> AsyncIterator[str]:
    """Format events, and emit a keepalive comment whenever nothing arrives for a while
    (a reasoning model can pause for 10+ seconds before its first token).

    When the consumer stops (browser disconnect) the source generator is closed at once,
    which closes the provider stream and stops token spend.
    """
    pending: asyncio.Future | None = asyncio.ensure_future(events.__anext__())
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=keepalive_seconds)
            if not done:
                yield KEEPALIVE
                continue
            try:
                name, data = pending.result()
            except StopAsyncIteration:
                pending = None
                return
            pending = asyncio.ensure_future(events.__anext__())
            yield format_event(name, data)
    finally:
        if pending is not None:  # a request for the next event is still in flight
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await events.aclose()
