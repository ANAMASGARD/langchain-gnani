from unittest.mock import Mock

import pytest
from langchain_core.documents.base import Blob
from langchain_tests.integration_tests import ToolsIntegrationTests
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_gnani import GnaniSTT, GnaniTTS
from langchain_gnani.tools import GnaniTextToSpeechTool, GnaniTranscribeTool


class TranscribeCases:
    @property
    def tool_constructor(self):
        return GnaniTranscribeTool

    @property
    def tool_constructor_params(self):
        return {
            "stt": GnaniSTT(api_key="unit-test"),
            "resolve_audio": lambda _: Blob.from_data(b"clip", mime_type="audio/wav"),
        }

    @property
    def tool_invoke_params_example(self):
        return {"audio_id": "recording-1"}

    @pytest.fixture(autouse=True)
    def provider(self, monkeypatch):
        monkeypatch.setattr(
            "gnani.stt.GnaniSTTClient.transcribe_bytes",
            Mock(return_value={"transcript": "hello"}),
        )


class SynthesizeCases:
    @property
    def tool_constructor(self):
        return GnaniTextToSpeechTool

    @property
    def tool_constructor_params(self):
        return {
            "tts": GnaniTTS(api_key="unit-test"),
            "store_audio": lambda _: "audio-1",
        }

    @property
    def tool_invoke_params_example(self):
        return {"text": "hello"}

    @pytest.fixture(autouse=True)
    def provider(self, monkeypatch):
        monkeypatch.setattr(
            "gnani.tts.GnaniTTSClient.synthesize", Mock(return_value=b"test")
        )


class TestTranscribeUnit(TranscribeCases, ToolsUnitTests):
    pass


class TestTranscribeIntegration(TranscribeCases, ToolsIntegrationTests):
    pass


class TestSynthesizeUnit(SynthesizeCases, ToolsUnitTests):
    pass


class TestSynthesizeIntegration(SynthesizeCases, ToolsIntegrationTests):
    pass
