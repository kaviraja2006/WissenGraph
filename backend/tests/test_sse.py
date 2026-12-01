import asyncio

from app.sse import KEEPALIVE, format_event, sse_stream


def test_event_format():
    assert format_event("token", {"text": "é"}) == 'event: token\ndata: {"text": "é"}\n\n'


def test_keepalive_is_sent_during_a_long_pause_without_losing_events():
    async def source():
        yield "retrieval", {"a": 1}
        await asyncio.sleep(0.35)
        yield "final", {"b": 2}

    async def run():
        return [x async for x in sse_stream(source(), keepalive_seconds=0.1)]

    out = asyncio.run(run())
    assert out[0] == format_event("retrieval", {"a": 1})
    assert out[-1] == format_event("final", {"b": 2})
    assert out.count(KEEPALIVE) >= 2
    assert [x for x in out if x != KEEPALIVE] == [out[0], out[-1]]


def test_closing_the_stream_closes_the_source_even_mid_pause():
    state = {"closed": False}

    async def source():
        try:
            yield "token", {}
            await asyncio.sleep(30)  # a model that is still thinking
            yield "token", {}
        finally:
            state["closed"] = True

    async def run():
        stream = sse_stream(source(), keepalive_seconds=0.05)
        assert await stream.__anext__() == format_event("token", {})
        assert await stream.__anext__() == KEEPALIVE
        await stream.aclose()  # browser disconnect

    asyncio.run(run())
    assert state["closed"]


def test_an_error_in_the_source_propagates():
    async def source():
        yield "token", {}
        raise RuntimeError("boom")

    async def run():
        return [x async for x in sse_stream(source(), keepalive_seconds=1)]

    import pytest

    with pytest.raises(RuntimeError):
        asyncio.run(run())
