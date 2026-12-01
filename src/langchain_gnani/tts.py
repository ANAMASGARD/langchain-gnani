"""Complete and streaming speech synthesis with Gnani Timbre."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import aclosing
from typing import Any, Literal, Self, cast

import httpx
from gnani.tts import AudioConfig, GnaniTTSClient
from langchain_core.runnables import RunnableConfig
from pydantic import Field, model_validator
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ._common import GnaniStreamError, SpeechRunnable
from .streaming import PhraseBuffer


def _audio(payload: dict[str, Any]) -> bytes:
    return base64.b64decode(payload.get("audio", ""), validate=True)


def _finish_wav(audio: bytes) -> bytes:
    """Fill the streaming size markers Timbre can leave on a completed RIFF/WAVE."""
    if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        return audio
    offset = 12
    while offset + 8 <= len(audio):
        size = struct.unpack_from("<I", audio, offset + 4)[0]
        if audio[offset : offset + 4] == b"data":
            unknown_riff = audio[4:8] == b"\xff" * 4
            if not unknown_riff and size != 0xFFFFFFFF:
                return audio
            fixed = bytearray(audio)
            if unknown_riff:
                struct.pack_into("<I", fixed, 4, len(audio) - 8)
            if size == 0xFFFFFFFF:
                struct.pack_into("<I", fixed, offset + 4, len(audio) - offset - 8)
            return bytes(fixed)
        offset += 8 + size + size % 2
    return audio


class _SSE:
    """Assemble SSE records before interpreting event names and their JSON bodies."""

    def __init__(self) -> None:
        self.event = ""
        self.data: list[str] = []
        self.complete = False

    def feed(self, line: str) -> bytes:
        if line:
            field, _, value = line.partition(":")
            if field == "event":
                self.event = value.strip()
            elif field == "data":
                self.data.append(value.removeprefix(" "))
            return b""
        event, self.event = self.event, ""
        if not self.data:
            return b""
        body = json.loads("\n".join(self.data))
        self.data.clear()
        if event == "error" or body.get("type") == "error" or body.get("error"):
            raise GnaniStreamError(
                str(body.get("message") or body.get("error") or "Timbre stream error")
            )
        self.complete = event == "complete" or body.get("is_final") is True
        return _audio(body)


class GnaniTTS(SpeechRunnable[str, bytes]):
    """Generate full audio with invoke, SSE chunks with stream, or WebSocket chunks with realtime."""

    model: Literal["timbre-v2.5", "timbre-v3.0"] = "timbre-v2.5"
    voice: str | None = None
    language: str = "auto"
    speed: float | None = None
    audio_config: AudioConfig = Field(default_factory=AudioConfig)

    @model_validator(mode="after")
    def _options(self) -> Self:
        if self.voice is None:
            self.voice = "Shivani" if self.model == "timbre-v3.0" else "Pranav"
        if self.voice not in GnaniTTSClient.supported_voices(self.model):
            raise ValueError(f"Unknown voice {self.voice!r} for {self.model}")
        if self.speed is not None:
            if self.model == "timbre-v2.5" and not 0.85 <= self.speed <= 1.15:
                raise ValueError("Timbre v2.5 speed must be between 0.85 and 1.15")
            if self.model == "timbre-v3.0" and self.speed not in (0.8, 1.0, 1.2):
                raise ValueError("Timbre v3.0 supports speeds 0.8, 1.0 and 1.2")
        return self

    def _body(self, text: str, *, streaming: bool = False) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("Provide nonempty text for Timbre")
        audio_config = self.audio_config.to_dict()
        if streaming and audio_config["container"] == "wav":
            # The streaming contract returns samples. Request them directly so
            # fragmented or per-chunk WAV headers never reach the audio device.
            audio_config["container"] = "raw"
        body: dict[str, Any] = {
            "text": text,
            "model": self.model,
            "voice": self.voice,
            "language": self.language,
            "audio_config": audio_config,
        }
        if self.speed is not None:
            body["speed"] = self.speed
        return body

    def _complete(self, text: str) -> bytes:
        body = self._body(text)
        if self.language == "hi-en" or self.audio_config.encoding == "pcm_s16le":
            response = httpx.post(
                self._url("/api/v1/tts/inference"),
                headers=self._headers(),
                json=body,
                timeout=self.timeout,
            )
            response.raise_for_status()
            audio = response.content
        else:
            client = GnaniTTSClient(
                self._key(), base_url=self.base_url, timeout=self.timeout
            )
            audio = client.synthesize(
                text,
                voice=self.voice,
                model=self.model,
                language=self.language,
                speed=self.speed,
                audio_config=self.audio_config,
            )
        return _finish_wav(audio)

    def invoke(
        self, input: str, config: RunnableConfig | None = None, **kwargs: Any
    ) -> bytes:
        return self._call_with_config(self._complete, input, config)

    def _chunks(self, inputs: Iterator[str]) -> Iterator[bytes]:
        for text in inputs:
            parser = _SSE()
            with httpx.stream(
                "POST",
                self._url("/api/v1/tts/sse"),
                headers=self._headers(),
                json=self._body(text, streaming=True),
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    chunk = parser.feed(line)
                    if chunk:
                        yield chunk
                    if parser.complete:
                        break
                if not parser.complete:
                    raise GnaniStreamError("Timbre SSE ended before its complete event")

    async def _achunks(self, inputs: AsyncIterator[str]) -> AsyncIterator[bytes]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async for text in inputs:
                parser = _SSE()
                async with client.stream(
                    "POST",
                    self._url("/api/v1/tts/sse"),
                    headers=self._headers(),
                    json=self._body(text, streaming=True),
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        chunk = parser.feed(line)
                        if chunk:
                            yield chunk
                        if parser.complete:
                            break
                    if not parser.complete:
                        raise GnaniStreamError(
                            "Timbre SSE ended before its complete event"
                        )

    def stream(
        self, input: str, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[bytes]:
        yield from self._transform_stream_with_config(
            iter([input]), self._chunks, config
        )

    def transform(
        self, input: Iterator[str], config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[bytes]:
        def phrases() -> Iterator[str]:
            buffer = PhraseBuffer()
            for fragment in input:
                yield from buffer.feed(fragment)
            if last := buffer.finish():
                yield last

        yield from self._transform_stream_with_config(phrases(), self._chunks, config)

    async def atransform(
        self,
        input: AsyncIterator[str],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[bytes, None]:
        async def phrases() -> AsyncIterator[str]:
            buffer = PhraseBuffer()
            async for fragment in input:
                for phrase in buffer.feed(fragment):
                    yield phrase
            if last := buffer.finish():
                yield last

        traced = self._atransform_stream_with_config(phrases(), self._achunks, config)
        async with aclosing(cast(AsyncGenerator[bytes, None], traced)) as stream:
            async for chunk in stream:
                yield chunk

    async def astream(
        self, input: str, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncGenerator[bytes, None]:
        async def once() -> AsyncIterator[str]:
            yield input

        traced = self._atransform_stream_with_config(once(), self._achunks, config)
        async with aclosing(cast(AsyncGenerator[bytes, None], traced)) as stream:
            async for chunk in stream:
                yield chunk

    async def realtime(self, text: str) -> AsyncGenerator[bytes, None]:
        """Stream one phrase on its own socket. Closing the iterator interrupts synthesis."""
        body = self._body(text, streaming=True)
        headers = self._headers()
        body["request_id"] = headers["X-API-Request-ID"]
        try:
            async with connect(
                self._ws_url("/api/v1/tts"),
                additional_headers=headers,
                open_timeout=self.timeout,
            ) as socket:
                await socket.send(json.dumps(body))
                while True:
                    async with asyncio.timeout(self.timeout):
                        message = await socket.recv()
                    if isinstance(message, bytes):
                        yield message
                        continue
                    event = json.loads(message)
                    if event.get("type") == "error":
                        raise GnaniStreamError(
                            event.get("message", "Timbre WebSocket error")
                        )
                    if event.get("type") in {"audio", "complete"}:
                        data = _audio(event.get("data") or {})
                        if data:
                            yield data
                        if event["type"] == "complete":
                            return
        except ConnectionClosed as exc:
            raise GnaniStreamError(
                "Timbre WebSocket closed before its complete event"
            ) from exc
