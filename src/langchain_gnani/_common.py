"""Shared authentication and transport settings for LangChain speech components."""

from __future__ import annotations

import os
from typing import Generic, TypeVar
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from langchain_core.runnables import RunnableSerializable
from pydantic import ConfigDict, Field, SecretStr

Input = TypeVar("Input")
Output = TypeVar("Output")
DEFAULT_BASE_URL = "https://api.vachana.ai"


class GnaniStreamError(RuntimeError):
    """The speech service reported an error or the stream ended prematurely."""


class SpeechRunnable(RunnableSerializable[Input, Output], Generic[Input, Output]):
    model_config = ConfigDict(extra="forbid")
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    base_url: str = DEFAULT_BASE_URL
    timeout: int = Field(default=60, gt=0)

    def _key(self) -> str:
        key = (
            self.api_key.get_secret_value()
            if self.api_key
            else os.getenv("GNANI_API_KEY")
        )
        if not key:
            raise ValueError(
                "Set GNANI_API_KEY or pass api_key to the speech component"
            )
        return key

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key-ID": self._key(), "X-API-Request-ID": str(uuid4())}

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def _ws_url(self, path: str) -> str:
        url = urlsplit(self._url(path))
        if url.scheme not in {"http", "https"}:
            raise ValueError("base_url must be an HTTP or HTTPS URL")
        return urlunsplit(
            ("wss" if url.scheme == "https" else "ws", url.netloc, url.path, "", "")
        )
