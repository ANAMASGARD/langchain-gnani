import asyncio
import json
from contextlib import aclosing
from unittest.mock import Mock

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents.base import Blob
from websockets.asyncio.server import serve

from langchain_gnani import GnaniStreamError, GnaniSTT


def test_callbacks_batch_and_secrets(monkeypatch):
    class Observer(BaseCallbackHandler):
        def __init__(self):
            self.tags = []

        def on_chain_start(self, serialized, inputs, *, tags=None, **kwargs):
            self.tags.append(tags)

    spy = Observer()
    monkeypatch.setattr(
        "gnani.stt.GnaniSTTClient.transcribe_bytes",
        Mock(return_value={"transcript": "heard"}),
    )
    stt = GnaniSTT(api_key="private-test-key")
    audio = Blob.from_data(b"bytes", mime_type="audio/wav")
    assert stt.batch(
        [audio, audio],
        config={"tags": ["voice"], "max_concurrency": 1, "callbacks": [spy]},
    ) == ["heard", "heard"]
    assert spy.tags == [["voice"], ["voice"]]
    assert "private-test-key" not in repr(stt) + stt.model_dump_json()


@pytest.mark.asyncio
async def test_streaming_runnable_produces_events_before_source_finishes():
    proceed = asyncio.Event()

    async def provider(ws):
        await ws.send('{"type":"connected"}')
        await ws.recv()
        await ws.send('{"type":"speech_start","utterance_id":"one"}')
        await proceed.wait()
        assert json.loads(await ws.recv())["type"] == "commit"
        await ws.send('{"type":"transcript","utterance_id":"one","text":"done"}')

    async def frames():
        yield bytes(1024)
        await proceed.wait()

    async with serve(provider, "127.0.0.1", 0) as server:
        url = "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
        stt = GnaniSTT(api_key="unit", base_url=url)
        async with aclosing(stt.as_streaming_runnable().atransform(frames())) as events:
            first = await asyncio.wait_for(anext(events), 3)
            assert first.type == "speech_start"
            proceed.set()
            assert [e.text async for e in events] == ["done"]


@pytest.mark.asyncio
async def test_unfinished_prisma_utterance_is_an_error():
    async def provider(ws):
        await ws.send('{"type":"connected"}')
        await ws.recv()
        await ws.send('{"type":"processing","segment_id":"x"}')
        await ws.recv()
        await ws.close()

    async def frames():
        yield bytes(1024)

    async with serve(provider, "127.0.0.1", 0) as server:
        url = "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
        stt = GnaniSTT(api_key="unit", base_url=url)
        with pytest.raises(GnaniStreamError, match="before"):
            _ = [e async for e in stt.as_streaming_runnable().atransform(frames())]


@pytest.mark.asyncio
async def test_late_first_event_and_aliases_drain_after_commit():
    async def provider(ws):
        await ws.send('{"type":"connected"}')
        await ws.recv()
        await ws.recv()
        await asyncio.sleep(2.1)
        await ws.send('{"type":"speech_start","utterance_id":0}')
        await ws.send('{"type":"processing","segment_id":"a"}')
        await ws.send(
            '{"type":"transcript","segment_id":"a","utterance_id":0,"text":"late"}'
        )

    async def frames():
        yield b"ab" * 512

    async with serve(provider, "127.0.0.1", 0) as server:
        url = "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
        stt = GnaniSTT(api_key="unit", base_url=url, timeout=5)
        assert [
            e.text
            async for e in stt.as_streaming_runnable().atransform(frames())
            if e.type == "transcript"
        ] == ["late"]


@pytest.mark.asyncio
async def test_stream_close_finishes_upstream_frames():
    closed = asyncio.Event()

    async def provider(ws):
        await ws.send('{"type":"connected"}')
        await ws.recv()
        await ws.send('{"type":"speech_start"}')
        await ws.wait_closed()

    async def frames():
        try:
            yield bytes(1024)
            await asyncio.Event().wait()
        finally:
            closed.set()

    async with serve(provider, "127.0.0.1", 0) as server:
        url = "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
        stt = GnaniSTT(api_key="unit", base_url=url)
        async with aclosing(stt.as_streaming_runnable().atransform(frames())) as events:
            assert (await anext(events)).type == "speech_start"
        assert closed.is_set()
