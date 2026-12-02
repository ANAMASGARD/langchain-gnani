![Gnani AI and LangChain](https://raw.githubusercontent.com/ANAMASGARD/langchain-gnani/v0.1.1/assets/gnani-langchain-banner.png)

# Gnani Speech for LangChain

`langchain-gnani` provides Python Runnables for Gnani Prisma speech-to-text and Timbre text-to-speech. Transcribe a recording in English or one of nine Indian languages, or connect both Runnables to a LangChain agent that listens and speaks.

[PyPI](https://pypi.org/project/langchain-gnani/) · [Gnani Speech API reference](https://docs.gnani.ai/api/introduction/introduction) · [Examples](https://github.com/ANAMASGARD/langchain-gnani/tree/main/examples) · [JavaScript / TypeScript integration](https://github.com/ANAMASGARD/gnani-langchain#readme)

## Installation

Requires Python 3.11 or later. Create a speech API key in the Gnani console and set it in the environment where your application runs. [Gnani console](https://app.gnani.ai/voice)

```sh
python -m pip install langchain-gnani
export GNANI_API_KEY="your-gnani-api-key"
```

## Quickstart

Save this as `quickstart.py` and run `python quickstart.py`. Timbre creates a playable `question.wav`, then Prisma transcribes it and prints the question. The example only needs your Gnani key.

```python
from pathlib import Path

from langchain_gnani import GnaniSTT, GnaniTTS

tts = GnaniTTS(model="timbre-v3.0", voice="Shivani", language="en-IN")
stt = GnaniSTT(model="prisma-v3.0", language_code="indic-auto")

recording = Path("question.wav")
recording.write_bytes(tts.invoke("What is the status of order forty two?"))
question = stt.invoke(recording)
print(question)
```

To transcribe an existing recording, pass its path to `stt.invoke()`. For audio already in memory, pass a LangChain `Blob` with an audio MIME type. Use `stt.transcribe()` when you also need the request ID, detected language or processing time. The async equivalents are `ainvoke()` and `atranscribe()`.

## Speech interfaces

| Task | Python API | Result |
| --- | --- | --- |
| Transcribe a recording up to 30 seconds | `stt.invoke(audio)` | Transcript string |
| Transcribe live audio over WebSocket | `stt.as_streaming_runnable()` | Speech events with completed transcripts |
| Transcribe long recordings or several files | `GnaniBatchSTT().transcribe(files)` | A job and its per-file results |
| Synthesize a complete recording | `tts.invoke(text)` | Audio bytes, WAV by default |
| Stream synthesis over server-sent events | `tts.stream(text)` or `tts.astream(text)` | Audio chunks as they arrive |
| Stream synthesis over WebSocket | `tts.realtime(text)` | Async audio chunks for one phrase |

Both Prisma and Timbre support v2.5 and v3.0. Prisma defaults to v2.5 with `en-IN`. Select v3.0 and `language_code="indic-auto"` for automatic language detection. It also supports mixed-language transcripts and hints such as names and topics. Timbre defaults to v2.5 with the Pranav voice. On v3.0 the default voice is Shivani. [Prisma model guide](https://docs.gnani.ai/api/STT/models/overview) · [Timbre voice catalog](https://docs.gnani.ai/api/TTS/available-voices)

## Use speech with a LangChain agent

Append this to the quickstart to save an agent’s answer as `reply.wav`. Install `langchain` and your chat provider’s integration, set `VOICE_CHAT_MODEL` to its `provider:model` identifier, and configure the provider’s credentials. For example, the OpenAI integration uses `langchain-openai` and `OPENAI_API_KEY`.

```python
import os

from langchain.agents import create_agent

agent = create_agent(
    model=os.environ["VOICE_CHAT_MODEL"],
    system_prompt="Answer briefly in the caller's language.",
)
turn = agent.invoke({"messages": [{"role": "user", "content": question}]})
Path("reply.wav").write_bytes(tts.invoke(turn["messages"][-1].text))
```

The file-to-file example adds an order lookup tool. To let an agent choose when to transcribe or synthesize, register `GnaniTranscribeTool` and `GnaniTextToSpeechTool` with callbacks that retrieve and store your application’s recordings. [Order lookup agent](https://github.com/ANAMASGARD/langchain-gnani/blob/main/examples/voice_agent.py) · [Speech tools](https://github.com/ANAMASGARD/langchain-gnani/blob/main/src/langchain_gnani/tools.py)

## Realtime audio

Feed Prisma a paced stream of mono, signed 16-bit little-endian PCM. At 16 kHz, send 1,024 bytes every 32 ms. This function yields the text of each completed utterance.

```python
from collections.abc import AsyncIterator

from langchain_gnani import GnaniSTT

async def transcribe_microphone(frames: AsyncIterator[bytes]) -> AsyncIterator[str]:
    stt = GnaniSTT(model="prisma-v3.0", language_code="indic-auto")
    recognizer = stt.as_streaming_runnable(sample_rate=16000)
    async for event in recognizer.atransform(frames):
        if event.type == "transcript":
            yield event.text
```

For explicit turn control, open `stt.realtime()` to send frames, commit an utterance and receive events. On the output side, streaming with the default WAV configuration delivers raw PCM samples for playback. To start speaking while a chat model is still generating text, compose `chat_model | StrOutputParser() | tts` and stream the chain. [Prisma realtime guide](https://docs.gnani.ai/api/STT/stt-websocket) · [Timbre streaming guide](https://docs.gnani.ai/api/TTS/tts-sse)

## Batch transcription

LangChain’s `stt.batch()` sends a separate REST request for each short recording. Use `GnaniBatchSTT` to submit longer recordings as one background job. The example enables speaker diarization and reads `RECORDING_URL` from the environment. Set it to a public or time-limited HTTPS download URL for your audio.

```python
import os

from langchain_gnani import GnaniBatchSTT

batch = GnaniBatchSTT()
result = batch.transcribe(
    [os.environ["RECORDING_URL"]],
    model="prisma-v3.0",
    language_code="indic-auto",
    diarization=True,
)
for recording in result:
    print(recording.name, recording.text if recording.ok else recording.error)
```

To resume a job from another process, save `job.id` when you call `job = batch.create_job(...)`. Retrieve the handle with `job = batch.get_job(job_id)`, wait with `job.wait()`, then read `job.files()`. The client also supports async jobs and cancellation.

For files larger than the SDK’s 10 MiB direct-upload limit, use a download URL. In a test with an 11.30 MiB WAV, both Prisma versions completed the job using this method. Gnani’s presigned upload endpoint returned HTTP 404 during job creation. [Batch guide and limits](https://docs.gnani.ai/api/STTBatch/Introduction) · [Upload issue and test results](https://github.com/Gnani-AI-Mintlify/gnani-vachana/issues/8#issuecomment-7319538127)

## Run the browser example locally

The browser example streams microphone audio and lets the caller interrupt a spoken reply. To run it on your machine, clone this repository and create `.env` from `.env.example`. For an OpenAI-backed agent, set `GNANI_API_KEY`, `OPENAI_API_KEY` and `VOICE_CHAT_MODEL` (for example, `openai:gpt-4.1-mini`). The demo dependency group includes the OpenAI integration. [Browser example source](https://github.com/ANAMASGARD/langchain-gnani/tree/main/examples/browser)

```sh
uv sync --locked --group demo
uv run --no-sync --env-file .env uvicorn examples.browser.server:app
```

The server prints the address you can open in a browser on the same machine.

## Development

Use Python 3.15 and uv to run the local checks.

```sh
uv sync --locked
uv run ruff check .
uv run mypy src
uv run pytest
```

To exercise both model versions over REST, streaming and batch with your Gnani account, run `GNANI_RUN_LIVE=1 uv run --env-file .env pytest tests/test_live.py`. [Live test suite](https://github.com/ANAMASGARD/langchain-gnani/blob/main/tests/test_live.py)

## License

This community-maintained integration is available under the [MIT License](https://github.com/ANAMASGARD/langchain-gnani/blob/main/LICENSE).
