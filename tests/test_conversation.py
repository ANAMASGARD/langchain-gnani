import asyncio

import pytest

from examples.browser.conversation import Conversation


@pytest.mark.asyncio
async def test_new_speech_cancels_queued_audio():
    started = asyncio.Event()
    cancelled = asyncio.Event()
    sent = []

    class Agent:
        async def astream(self, *args, **kwargs):
            from langchain_core.messages import AIMessageChunk

            yield (
                "messages",
                (
                    AIMessageChunk(content="First sentence. More follows."),
                    {"langgraph_node": "model"},
                ),
            )

    async def synth(text):
        try:
            yield b"first"
            started.set()
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def send(event):
        sent.append(event)

    async def audio(turn, chunk):
        sent.append((turn, chunk))

    talk = Conversation(Agent(), synth, send, audio)
    await talk.transcript("First question")
    await asyncio.wait_for(started.wait(), 2)
    await talk.interrupt()
    assert cancelled.is_set()
    assert sent[-1] == {"type": "interrupt", "turn": talk.turn}
    assert (talk.turn - 1, b"first") in sent
    await talk.close()


@pytest.mark.asyncio
async def test_slow_previous_transcript_cannot_trigger_a_reply():
    from unittest.mock import AsyncMock

    from langchain_gnani import TranscriptEvent

    talk = Conversation(None, None, AsyncMock(), None)
    talk.transcript = AsyncMock()
    await talk.recognize(TranscriptEvent(type="speech_start", utterance_id=0))
    await talk.recognize(TranscriptEvent(type="speech_start", utterance_id=1))
    await talk.recognize(TranscriptEvent(type="transcript", utterance_id=0, text="old"))
    await talk.recognize(TranscriptEvent(type="transcript", utterance_id=1, text="new"))
    talk.transcript.assert_awaited_once_with("new")
