import asyncio
from unittest.mock import Mock

import pytest
from langchain_core.documents.base import Blob

from langchain_gnani import GnaniSTT, GnaniTTS


def test_recording_and_blob_share_transcript(monkeypatch, tmp_path):
    from gnani.stt import GnaniSTTClient

    result = {
        "transcript": "नमस्ते",
        "request_id": "r1",
        "detected_language_code": "hi-IN",
        "model": "prisma-v3.0",
    }
    call = Mock(return_value=result)
    monkeypatch.setattr(GnaniSTTClient, "transcribe_bytes", call)
    stt = GnaniSTT(api_key="test", model="prisma-v3.0", language_code="indic-auto")
    blob = Blob.from_data(b"clip", mime_type="audio/mpeg")
    assert stt.transcribe(blob).request_id == "r1"
    assert asyncio.run(stt.ainvoke(blob)) == "नमस्ते"
    assert call.call_args.kwargs["filename"].endswith(".mp3")
    monkeypatch.setattr(
        GnaniSTTClient, "transcribe", Mock(return_value={"transcript": ""})
    )
    p = tmp_path / "short.wav"
    p.write_bytes(b"silence")
    assert stt.invoke(p) == ""


def test_complete_audio_uses_model_voice(monkeypatch):
    from gnani.tts import GnaniTTSClient

    call = Mock(return_value=b"audio")
    monkeypatch.setattr(GnaniTTSClient, "synthesize", call)
    synth = GnaniTTS(api_key="test", model="timbre-v3.0")
    assert synth.invoke("नमस्ते") == b"audio"
    assert call.call_args.kwargs["voice"] == "Shivani"
    with pytest.raises(ValueError, match="voice"):
        GnaniTTS(api_key="test", model="timbre-v3.0", voice="Nalini")
