"""Local microphone demo. Run with uvicorn examples.browser.server:app."""

import asyncio
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from examples.voice_agent import build_agent
from langchain_gnani import AudioConfig, GnaniSTT, GnaniTTS

app = FastAPI()
assets = Path(__file__).parent


@app.get("/")
async def index():
    return FileResponse(assets / "index.html")


@app.get("/audio.js")
async def audio_worklet():
    return FileResponse(assets / "audio.js", media_type="text/javascript")


@app.get("/app.js")
async def script():
    return FileResponse(assets / "app.js", media_type="text/javascript")


@app.websocket("/voice")
async def voice(websocket: WebSocket):
    from .conversation import Conversation

    origin = websocket.headers.get("origin")
    if origin and urlsplit(origin).netloc != websocket.headers.get("host"):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    connection_tasks = []
    conversation = None
    try:
        agent = build_agent()
        stt = GnaniSTT(model="prisma-v3.0", language_code="indic-auto")
        tts = GnaniTTS(
            model="timbre-v3.0",
            voice="Shivani",
            language="auto",
            audio_config=AudioConfig(container="raw", sample_rate=16000),
        )

        async def send_audio(turn, data):
            await websocket.send_bytes(turn.to_bytes(4, "big") + data)

        conversation = Conversation(
            agent, tts.realtime, websocket.send_json, send_audio
        )
        async with stt.realtime(sample_rate=16000) as microphone:
            await websocket.send_json({"type": "ready"})

            async def capture():
                while True:
                    await microphone.send_audio(await websocket.receive_bytes())

            async def recognize():
                async for event in microphone:
                    if event.type == "speech_start":
                        await conversation.interrupt()
                    elif event.type == "transcript":
                        await conversation.transcript(event.text)
                    elif event.type == "error":
                        await websocket.send_json(
                            {"type": "error", "text": "Prisma interrupted recognition."}
                        )

            connection_tasks = [
                asyncio.create_task(capture()),
                asyncio.create_task(recognize()),
            ]
            try:
                done, _ = await asyncio.wait(
                    connection_tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    task.result()
            finally:
                for task in connection_tasks:
                    task.cancel()
                await asyncio.gather(*connection_tasks, return_exceptions=True)
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 -- third-party errors cannot cross the socket boundary
        with suppress(RuntimeError, OSError, WebSocketDisconnect):
            await websocket.send_json(
                {
                    "type": "error",
                    "text": "Voice session failed (" + type(exc).__name__ + ").",
                }
            )
    finally:
        if conversation:
            await conversation.close()
        with suppress(RuntimeError, OSError, WebSocketDisconnect):
            await websocket.close()
