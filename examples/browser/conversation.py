"""Turn ownership and cancellation for a single browser conversation."""

import asyncio
import re
from contextlib import aclosing, suppress

from langchain_core.messages import AIMessageChunk, HumanMessage


def take_phrase(buffer):
    boundary = re.search(r"[.!?।](?:\s+|$)", buffer)
    if boundary:
        return buffer[: boundary.end()].strip(), buffer[boundary.end() :]
    if len(buffer) > 180:
        cut = buffer.rfind(" ", 0, 180)
        if cut > 0:
            return buffer[:cut], buffer[cut + 1 :]
    return "", buffer


class Conversation:
    def __init__(self, agent, synthesize, send_event, send_audio):
        self.agent = agent
        self.synthesize = synthesize
        self.send_event = send_event
        self.send_audio = send_audio
        self.history = []
        self.turn = 0
        self.reply = None

    async def close(self):
        if self.reply is not None:
            self.reply.cancel()
            with suppress(asyncio.CancelledError):
                await self.reply
            self.reply = None

    async def interrupt(self):
        self.turn += 1
        # Flush playback before waiting for a slow upstream cancellation.
        await self.send_event({"type": "interrupt", "turn": self.turn})
        await self.close()

    async def transcript(self, text):
        if not text.strip():
            return
        if self.turn == 0 or self.reply is not None:
            await self.interrupt()
        self.history.append(HumanMessage(content=text))
        await self.send_event({"type": "user", "text": text, "turn": self.turn})
        self.reply = asyncio.create_task(self._answer(self.turn))

    async def _speak(self, turn, phrase):
        if turn != self.turn:
            return
        await self.send_event({"type": "assistant", "text": phrase, "turn": turn})
        async with aclosing(self.synthesize(phrase)) as audio:
            async for chunk in audio:
                if turn != self.turn:
                    return
                await self.send_audio(turn, chunk)

    async def _answer(self, turn):
        buffer = ""
        history = None
        try:
            updates = self.agent.astream(
                {"messages": list(self.history)}, stream_mode=["messages", "values"]
            )
            async with aclosing(updates) as stream:
                async for mode, value in stream:
                    if mode == "values":
                        history = value["messages"]
                    elif mode == "messages":
                        msg, meta = value
                        if (
                            not isinstance(msg, AIMessageChunk)
                            or meta.get("langgraph_node") != "model"
                        ):
                            continue
                        buffer += msg.text
                        while True:
                            phrase, buffer = take_phrase(buffer)
                            if not phrase:
                                break
                            await self._speak(turn, phrase)
            if buffer.strip():
                await self._speak(turn, buffer.strip())
            if history is not None and turn == self.turn:
                self.history = list(history)
            await self.send_event({"type": "done", "turn": turn})
        except Exception as exc:  # noqa: BLE001 -- contain provider failures within this turn
            # Provider URLs and request payloads may carry application data.
            await self.send_event(
                {
                    "type": "error",
                    "text": "Reply failed (" + type(exc).__name__ + ").",
                    "turn": turn,
                }
            )
