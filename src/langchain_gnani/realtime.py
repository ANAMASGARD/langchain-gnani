"""The public Prisma realtime protocol, including control frames and VAD events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from gnani.stt import STREAM_SUPPORTED_SAMPLE_RATES, validate_stream_tuning
from pydantic import BaseModel, ConfigDict
from websockets.asyncio.client import ClientConnection, connect
from websockets.datastructures import Headers

from ._common import GnaniStreamError

# websockets 14–16 serialize headers as UTF-8. Newer releases preserve Latin-1
# bytes. Gnani accepts raw UTF-8 for free-text hints in the upgrade request.
_UTF8_HEADERS = "é".encode() in Headers({"x": "é"}).serialize()


class TranscriptEvent(BaseModel):
    """A server event. Only transcript events contain a completed utterance."""

    model_config = ConfigDict(extra="allow")
    type: str
    text: str = ""
    request_id: str | None = None
    utterance_id: str | int | None = None
    segment_id: str | None = None
    segment_index: int | str | None = None
    detected_language_code: str | None = None
    audio_duration_ms: float | None = None

    @property
    def identifiers(self) -> dict[str, str]:
        return {
            key: str(value)
            for key, value in (
                ("utterance", self.utterance_id),
                ("segment", self.segment_id),
            )
            if value is not None
        }


def _track_utterance(
    pending: list[set[tuple[str, str]]], event: TranscriptEvent
) -> None:
    if event.type not in {"speech_start", "processing", "transcript"}:
        return
    ids = set(event.identifiers.items())
    matching = [group for group in pending if group & ids]
    if not matching and event.type != "speech_start" and pending:
        # Prisma v2.5 can omit IDs on start/processing. Match the oldest
        # unlabelled utterance, or the oldest outstanding one for an unlabelled final.
        matching = [group for group in pending if not group][:1] if ids else pending[:1]
    for group in matching:
        pending.remove(group)
        ids.update(group)
    if event.type != "transcript":
        pending.append(ids)


class STTSession:
    def __init__(
        self, socket: ClientConnection, timeout: int, connected: TranscriptEvent
    ):
        self._socket = socket
        self.timeout = timeout
        self.connected = connected

    async def send_audio(self, frame: bytes) -> None:
        if len(frame) != 1024:
            raise ValueError(
                "Prisma expects exactly 1024 bytes of mono PCM16 per frame"
            )
        await self._socket.send(frame)

    async def commit(self) -> None:
        await self._socket.send('{"type":"commit"}')

    async def update_settings(self, **changes: Any) -> None:
        allowed = {
            "language_code",
            "format",
            "itn_native_numerals",
            "substitution",
            "bias",
        }
        if not changes or changes.keys() - allowed:
            raise ValueError(
                "Supported mid-session settings: " + ", ".join(sorted(allowed))
            )
        await self._socket.send(json.dumps({"type": "update_settings", **changes}))

    async def __aiter__(self) -> AsyncGenerator[TranscriptEvent, None]:
        async for message in self._socket:
            yield TranscriptEvent.model_validate_json(message)


@asynccontextmanager
async def connect_stt(
    url: str,
    headers: dict[str, str],
    fields: dict[str, str],
    sample_rate: int,
    vad: dict[str, float],
    timeout: int,
) -> AsyncIterator[STTSession]:
    if sample_rate not in STREAM_SUPPORTED_SAMPLE_RATES:
        raise ValueError(f"Unsupported Prisma sample rate {sample_rate}")
    for name, value in fields.items():
        if "\r" in value or "\n" in value:
            raise ValueError(f"Realtime {name} must fit on one HTTP header line")
        headers[name] = value if _UTF8_HEADERS else value.encode().decode("latin-1")
    headers["x-sample-rate"] = str(sample_rate)
    for name, setting in vad.items():
        validate_stream_tuning(name, setting)
        headers["x-" + name.replace("_", "-")] = str(setting)
    async with connect(url, additional_headers=headers, open_timeout=timeout) as socket:
        async with asyncio.timeout(timeout):
            greeting = TranscriptEvent.model_validate_json(await socket.recv())
        if greeting.type != "connected":
            raise GnaniStreamError(
                str(getattr(greeting, "message", "Prisma handshake failed"))
            )
        yield STTSession(socket, timeout, greeting)


async def transform_audio(
    session: STTSession, frames: AsyncIterator[bytes]
) -> AsyncGenerator[TranscriptEvent, None]:
    """Read events concurrently, commit at EOF and drain pending recognition."""

    async def send() -> bool:
        has_frames = False
        async for frame in frames:
            await session.send_audio(frame)
            has_frames = True
        await session.commit()
        return has_frames

    source = asyncio.create_task(send())
    events = session.__aiter__()
    reading = asyncio.ensure_future(anext(events))
    finished_input = False
    pending: list[set[tuple[str, str]]] = []
    loop = asyncio.get_running_loop()
    deadline = 0.0
    try:
        while True:
            waiting = {reading} if finished_input else {reading, source}
            timeout = max(0.0, deadline - loop.time()) if finished_input else None
            done, _ = await asyncio.wait(
                waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                if pending:
                    raise GnaniStreamError(
                        "Prisma timed out before the final transcript"
                    )
                return
            if not finished_input and source in done:
                if not source.result():
                    return
                finished_input = True
                deadline = loop.time() + session.timeout
            if reading in done:
                try:
                    event = reading.result()
                except StopAsyncIteration:
                    if pending or not finished_input:
                        raise GnaniStreamError(
                            "Prisma closed before the input or transcript finished"
                        )
                    return
                if event.type == "error":
                    raise GnaniStreamError(
                        str(getattr(event, "message", "Prisma stream failed"))
                    )
                _track_utterance(pending, event)
                yield event
                if finished_input and event.type == "transcript" and not pending:
                    return
                reading = asyncio.ensure_future(anext(events))
    finally:
        source.cancel()
        reading.cancel()
        await asyncio.gather(source, reading, return_exceptions=True)
        await events.aclose()
