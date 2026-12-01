"""Recorded and realtime speech recognition with Gnani Prisma."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Self

import httpx
from gnani.stt import GnaniSTTClient
from langchain_core.documents.base import Blob
from langchain_core.runnables import Runnable, RunnableConfig, RunnableGenerator
from pydantic import BaseModel, Field, model_validator

from ._common import SpeechRunnable
from .realtime import STTSession, TranscriptEvent, connect_stt, transform_audio

AudioInput = str | Path | Blob
PrismaModel = Literal["prisma-v2.5", "prisma-v3.0"]
OutputStyle = Literal["verbatim", "transcribe", "codemix", "transliterate"]
_MIME_EXTENSIONS = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/aac": ".aac",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
}


class Transcript(BaseModel):
    """A completed REST transcript and metadata supplied by Prisma."""

    text: str = Field(validation_alias="transcript")
    request_id: str | None = None
    model: str | None = None
    detected_language_code: str | None = None
    processing_time: float | None = None
    end_to_end_latency: float | None = None
    truncated: bool = False


class Substitution(BaseModel):
    patterns: list[str] = Field(min_length=1)
    replacement: str


def _blob_name(blob: Blob) -> str:
    if blob.path and Path(blob.path).suffix:
        return Path(blob.path).name
    suffix = _MIME_EXTENSIONS.get((blob.mimetype or "").split(";")[0])
    if not suffix:
        raise ValueError(
            "Provide an audio Blob with a filename or supported audio MIME type"
        )
    return "audio" + suffix


class GnaniSTT(SpeechRunnable[AudioInput, str]):
    """Transcribe a recording of up to 30 seconds or open a live PCM session."""

    model: PrismaModel = "prisma-v2.5"
    language_code: str = "en-IN"
    format: OutputStyle = "verbatim"
    itn_native_numerals: bool = False
    keyterms: list[str] = Field(default_factory=list, max_length=200)
    topic: str | None = Field(default=None, max_length=1600)
    previous_text: str | None = None
    speaker_names: list[str] = Field(default_factory=list, max_length=4)
    bias_list: list[str] = Field(default_factory=list, max_length=100)
    bias_score: float | None = None
    substitution_map: list[Substitution] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def _model_options(self) -> Self:
        if self.model == "prisma-v2.5" and (
            self.keyterms
            or self.topic
            or self.previous_text
            or self.speaker_names
            or self.format in {"codemix", "transliterate"}
        ):
            raise ValueError(
                "Context hints, codemix and transliterate require prisma-v3.0"
            )
        if self.model == "prisma-v3.0" and (
            self.bias_list or self.bias_score is not None
        ):
            raise ValueError(
                "Word boosting uses prisma-v2.5. Use keyterms on prisma-v3.0"
            )
        if bool(self.bias_list) != (self.bias_score is not None):
            raise ValueError("Pass bias_list and bias_score together")
        if self.bias_score is not None and self.bias_score not in (0, 0.5, 1, 1.5, 2):
            raise ValueError("bias_score must be 0, 0.5, 1, 1.5 or 2")
        return self

    def _fields(self) -> dict[str, str]:
        fields = {
            "model": self.model,
            "language_code": self.language_code,
            "format": self.format,
        }
        if self.itn_native_numerals:
            fields["itn_native_numerals"] = "true"
        for name in ("topic", "previous_text"):
            value = getattr(self, name)
            if value:
                fields[name] = value
        for name in ("keyterms", "speaker_names", "bias_list"):
            value = getattr(self, name)
            if value:
                fields[name] = json.dumps(value)
        if self.bias_score is not None:
            fields["bias_score"] = str(self.bias_score)
        if self.substitution_map:
            fields["enable_substitution"] = "true"
            fields["substitution_map"] = json.dumps(
                [rule.model_dump() for rule in self.substitution_map]
            )
        return fields

    def transcribe(self, audio: AudioInput) -> Transcript:
        """Return the transcript, including optional language and request metadata."""
        blob = audio if isinstance(audio, Blob) else Blob.from_path(audio)
        name = _blob_name(blob)

        # Use the public API vocabulary for options the SDK omits or sends under legacy names.
        if (
            self.keyterms
            or self.speaker_names
            or self.topic
            or self.previous_text
            or self.bias_list
            or self.substitution_map
            or "," in self.language_code
        ):
            with (
                httpx.Client(timeout=self.timeout) as client,
                blob.as_bytes_io() as stream,
            ):
                response = client.post(
                    self._url("/stt/v3"),
                    headers=self._headers(),
                    data=self._fields(),
                    files={"audio_file": (name, stream)},
                )
                response.raise_for_status()
                result = response.json()
        else:
            sdk = GnaniSTTClient(
                self._key(), base_url=self.base_url, timeout=self.timeout
            )
            options: dict[str, Any] = {
                "model": self.model,
                "language_code": self.language_code,
                "format": self.format,
                "itn_native_numerals": self.itn_native_numerals,
            }
            if blob.data is None and blob.path is not None:
                result = sdk.transcribe(Path(blob.path), **options)
            else:
                result = sdk.transcribe_bytes(blob.as_bytes(), filename=name, **options)
        return Transcript.model_validate(result)

    async def atranscribe(self, audio: AudioInput) -> Transcript:
        return await asyncio.to_thread(self.transcribe, audio)

    def invoke(
        self, input: AudioInput, config: RunnableConfig | None = None, **kwargs: Any
    ) -> str:
        return self._call_with_config(
            lambda audio: self.transcribe(audio).text, input, config
        )

    @asynccontextmanager
    async def realtime(
        self, *, sample_rate: int = 16000, **vad: float
    ) -> AsyncIterator[STTSession]:
        async with connect_stt(
            self._ws_url("/stt/v3/stream"),
            self._headers(),
            self._fields(),
            sample_rate,
            vad,
            self.timeout,
        ) as session:
            yield session

    def as_streaming_runnable(
        self, *, sample_rate: int = 16000, **vad: float
    ) -> Runnable[bytes, TranscriptEvent]:
        """Transform a live stream of 1,024-byte mono PCM frames into speech events."""

        async def recognize(
            frames: AsyncIterator[bytes],
        ) -> AsyncIterator[TranscriptEvent]:
            async with (
                self.realtime(sample_rate=sample_rate, **vad) as session,
                aclosing(transform_audio(session, frames)) as events,
            ):
                async for event in events:
                    yield event

        return RunnableGenerator(recognize, name="GnaniRealtimeSTT")
