"""LangChain agent tools using application-owned audio references."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.documents.base import Blob
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from .stt import AudioInput, GnaniSTT
from .tts import GnaniTTS


class _Clip(BaseModel):
    audio_id: str = Field(
        description="Identifier of a recording available to this application"
    )


class _Text(BaseModel):
    text: str = Field(description="Words to speak in the selected voice")


class GnaniTranscribeTool(BaseTool):
    name: str = "gnani_transcribe"
    description: str = (
        "Transcribe a short recording using its application-provided audio ID."
    )
    args_schema: type[BaseModel] = _Clip
    response_format: Literal["content_and_artifact"] = "content_and_artifact"
    stt: GnaniSTT = Field(default_factory=GnaniSTT, exclude=True)
    resolve_audio: Callable[[str], AudioInput] = Field(exclude=True, repr=False)

    def _run(self, audio_id: str) -> tuple[str, dict[str, object]]:
        result = self.stt.transcribe(self.resolve_audio(audio_id))
        return result.text, {
            "audio_id": audio_id,
            **result.model_dump(exclude={"text"}, exclude_none=True),
        }


class GnaniTextToSpeechTool(BaseTool):
    name: str = "gnani_text_to_speech"
    description: str = (
        "Speak the supplied text and return a reference to the generated audio."
    )
    args_schema: type[BaseModel] = _Text
    response_format: Literal["content_and_artifact"] = "content_and_artifact"
    tts: GnaniTTS = Field(default_factory=GnaniTTS, exclude=True)
    store_audio: Callable[[Blob], str] = Field(exclude=True, repr=False)

    def _run(
        self, text: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> tuple[str, dict[str, str]]:
        data = self.tts.invoke(
            text, config={"callbacks": run_manager.get_child()} if run_manager else None
        )
        cfg = self.tts.audio_config
        mime = {
            "wav": "audio/wav",
            "mp3": "audio/mpeg",
            "ogg": "audio/ogg",
            "mulaw": "audio/basic",
            "alaw": "audio/alaw",
        }.get(cfg.container, "application/octet-stream")
        if cfg.encoding == "oggopus":
            mime = "audio/ogg"
        audio_id = self.store_audio(
            Blob.from_data(
                data, mime_type=mime, metadata={"audio_config": cfg.to_dict()}
            )
        )
        return "Speech generated.", {"audio_id": audio_id, "mime_type": mime}
