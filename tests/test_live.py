"""Opt-in, billable provider tests. Run serially with GNANI_RUN_LIVE=1."""

import asyncio
import io
import os
import time
import wave
from contextlib import aclosing
from pathlib import Path

import httpx
import pytest
from langchain_core.documents.base import Blob

from langchain_gnani import AudioConfig, GnaniBatchSTT, GnaniSTT, GnaniTTS

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("GNANI_RUN_LIVE") != "1", reason="explicit live opt-in required"
    ),
]
PUBLIC_CLIP = "https://raw.githubusercontent.com/Uberi/speech_recognition/master/tests/english.wav"


def refused(exc):
    response = getattr(exc, "response", None)
    return (
        getattr(exc, "status_code", None) == 429
        or getattr(response, "status_code", None) == 429
    )


def admitted(call):
    for attempt in range(4):
        try:
            return call()
        except Exception as exc:
            if not refused(exc) or attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


@pytest.fixture(scope="module", params=["v2.5", "v3.0"])
def voice(request):
    version = request.param
    hindi = version == "v3.0"
    lang = "hi-IN" if hindi else "en-IN"
    text = (
        "नमस्ते, मेरे ऑर्डर की स्थिति क्या है?"
        if hindi
        else "What is the status of order forty two?"
    )
    tts = GnaniTTS(
        model="timbre-" + version,
        language=lang,
        audio_config=AudioConfig(sample_rate=16000),
    )
    data = admitted(lambda: tts.invoke(text))
    with wave.open(io.BytesIO(data), "rb") as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (
            16000,
            1,
            2,
        )
        pcm = clip.readframes(clip.getnframes())
        assert clip.getnframes() * clip.getsampwidth() * clip.getnchannels() == len(pcm)
    if directory := os.getenv("GNANI_TEST_OUTPUT"):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / (version + ".wav")).write_bytes(data)
    stt = GnaniSTT(
        model="prisma-" + version, language_code="indic-auto" if hindi else lang
    )
    return version, lang, text, tts, stt, data, pcm


def assert_speech(data):
    assert len(data) > 1600 and len(set(data)) > 8
    assert not (data.startswith(b"RIFF") and data[8:12] == b"WAVE")


def test_rest_roundtrip(voice):
    _, _, _, _, stt, wav, _ = voice
    result = admitted(
        lambda: stt.transcribe(Blob.from_data(wav, mime_type="audio/wav"))
    )
    assert result.request_id and result.text.strip()
    if stt.model == "prisma-v3.0":
        assert any("\u0900" <= c <= "\u097f" for c in result.text)
    else:
        assert "order" in result.text.lower()


def test_sse_audio(voice):
    _, _, text, tts, *_ = voice
    chunks = admitted(lambda: list(tts.stream(text)))
    assert_speech(b"".join(chunks))


def test_websocket_audio(voice):
    _, _, text, tts, *_ = voice

    async def listen():
        async with aclosing(tts.realtime(text)) as stream:
            return b"".join([chunk async for chunk in stream])

    assert_speech(admitted(lambda: asyncio.run(listen())))


def test_websocket_transcript(voice):
    _, _, _, _, stt, _, pcm = voice

    async def run():
        async with stt.realtime() as session:

            async def feed():
                audio = pcm + bytes(32000)
                audio += bytes(-len(audio) % 1024)
                for offset in range(0, len(audio), 1024):
                    await session.send_audio(audio[offset : offset + 1024])
                    await asyncio.sleep(0.032)
                await session.commit()

            async with asyncio.TaskGroup() as tasks:
                sender = tasks.create_task(feed())
                async with asyncio.timeout(45):
                    async for event in session:
                        if event.type == "error":
                            raise RuntimeError(str(event))
                        if event.type == "transcript" and event.text.strip():
                            sender.cancel()
                            return event.text
        raise AssertionError("Prisma closed without a transcript")

    assert admitted(lambda: asyncio.run(run()))


def test_batch_upload_and_resume(voice):
    _, lang, _, _, stt, wav, _ = voice
    batch = GnaniBatchSTT()
    job = batch.create_job(
        [("sample.wav", wav)], language_code=lang, model=stt.model, start=False
    )
    resumed = batch.get_job(job.id)
    resumed.start()
    resumed.wait(timeout=450)
    files = resumed.files()
    assert len(files) == 1 and files[0].ok and files[0].text.strip()


def test_batch_public_url():
    result = GnaniBatchSTT().transcribe(
        [PUBLIC_CLIP],
        language_code="en-IN",
        model="prisma-v2.5",
        timeout=450,
        progress=False,
    )
    assert result[0].ok and result[0].text.strip()


def test_presigned_upload(voice):
    version, lang, _, _, stt, wav, _ = voice
    if version != "v3.0":
        pytest.skip("one independent presigned upload probe")
    base = "https://api.vachana.ai/stt/v3/batch"
    headers = {"X-API-Key-ID": os.environ["GNANI_API_KEY"]}

    def create():
        response = httpx.post(
            base + "/v2/jobs",
            headers=headers,
            timeout=30,
            json={
                "config": {"model": stt.model, "language_code": lang},
                "source": {
                    "type": "direct_upload_url",
                    "files": [{"filename": "short.wav"}],
                },
            },
        )
        if response.status_code == 404:
            pytest.xfail(
                "Gnani returned 404 on the documented presigned creation route"
            )
        response.raise_for_status()
        return response.json()

    job = admitted(create)
    httpx.put(job["uploads"][0]["url"], content=wav, timeout=60).raise_for_status()
    resumed = GnaniBatchSTT().get_job(job["job_id"])
    resumed.start().wait(timeout=450)
    assert resumed.files()[0].text.strip()


def test_advanced_recognition(voice):
    version, _, _, _, _, wav, _ = voice
    if version == "v2.5":
        stt = GnaniSTT(
            bias_list=["order"],
            bias_score=1.0,
            substitution_map=[{"patterns": ["order"], "replacement": "OrderLookup"}],
        )
    else:
        stt = GnaniSTT(
            model="prisma-v3.0",
            language_code="hi-IN,en-IN",
            format="transliterate",
            keyterms=["ऑर्डर"],
            topic="ऑर्डर की स्थिति",
            speaker_names=["Anita"],
        )
    heard = admitted(lambda: stt.invoke(Blob.from_data(wav, mime_type="audio/wav")))
    if version == "v2.5":
        assert "orderlookup" in heard.lower()
    else:
        assert heard.strip() and not any("\u0900" <= c <= "\u097f" for c in heard)


def test_hinglish_async_sse():
    tts = GnaniTTS(
        model="timbre-v3.0", language="hi-en", audio_config=AudioConfig(container="raw")
    )

    async def synthesize():
        async with aclosing(tts.astream("नमस्ते, your order is ready.")) as chunks:
            return b"".join([part async for part in chunks])

    assert_speech(admitted(lambda: asyncio.run(synthesize())))


def test_live_update_settings():
    stt = GnaniSTT(
        model="prisma-v3.0",
        language_code="indic-auto",
        topic="ऑर्डर की स्थिति",
        previous_text="नमस्ते",
        speaker_names=["Anita"],
        keyterms=["ऑर्डर"],
    )

    async def acknowledge():
        async with stt.realtime() as session, asyncio.timeout(20):
            await session.update_settings(format="codemix")
            async for event in session:
                if event.type == "error":
                    raise RuntimeError(str(event))
                if event.type == "settings_updated":
                    return True
        return False

    assert admitted(lambda: asyncio.run(acknowledge()))
