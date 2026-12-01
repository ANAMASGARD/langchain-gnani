import asyncio
from unittest.mock import patch

from langchain_core.documents.base import Blob
from langchain_core.messages import ToolMessage

from langchain_gnani import GnaniSTT, GnaniTTS
from langchain_gnani.tools import GnaniTextToSpeechTool, GnaniTranscribeTool


def test_agent_tool_messages_and_direct_call():
    recording = Blob.from_data(b"test", mime_type="audio/wav")
    stt = GnaniTranscribeTool(
        stt=GnaniSTT(api_key="test"), resolve_audio={"clip": recording}.__getitem__
    )
    stored = {}

    def save(audio):
        stored["out"] = audio
        return "out"

    tts = GnaniTextToSpeechTool(tts=GnaniTTS(api_key="test"), store_audio=save)
    with patch(
        "gnani.stt.GnaniSTTClient.transcribe_bytes",
        return_value={"transcript": "hello"},
    ):
        assert stt.invoke({"audio_id": "clip"}) == "hello"
    with patch("gnani.tts.GnaniTTSClient.synthesize", return_value=b"sample"):
        result = asyncio.run(
            tts.ainvoke(
                {
                    "name": tts.name,
                    "args": {"text": "hello"},
                    "id": "call",
                    "type": "tool_call",
                }
            )
        )
    assert isinstance(result, ToolMessage)
    assert result.artifact["audio_id"] == "out"
    assert stored["out"].as_bytes() == b"sample"
    assert "sample" not in result.content
