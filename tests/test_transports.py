import asyncio
import base64
import json
import threading
from contextlib import aclosing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from langchain_core.documents.base import Blob
from websockets.asyncio.server import serve

from langchain_gnani import GnaniStreamError, GnaniSTT, GnaniTTS


@contextmanager
def endpoint(handler):
    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            self.payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            handler(self)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        server.daemon_threads = True
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_advanced_prisma_form():
    requests = []

    def handle(r):
        requests.append((r.path, r.headers, r.payload))
        r.send_response(200)
        r.end_headers()
        r.wfile.write(b'{"transcript":"spoken","request_id":"abc"}')

    with endpoint(handle) as url:
        model = GnaniSTT(
            api_key="unit",
            base_url=url,
            model="prisma-v3.0",
            language_code="hi-IN,en-IN",
            keyterms=["HDFC"],
            format="codemix",
        )
        assert model.invoke(Blob.from_data(b"input", mime_type="audio/wav")) == "spoken"
    path, headers, form = requests[0]
    assert path == "/stt/v3" and headers["X-API-Key-ID"] == "unit"
    for field in (
        b'filename="audio.wav"',
        b'name="keyterms"',
        b'["HDFC"]',
        b"hi-IN,en-IN",
        b"codemix",
    ):
        assert field in form


def test_sse_yields_before_completion_and_never_retries():
    release = threading.Event()
    requests = []

    def handle(r):
        requests.append(r.path)
        r.send_response(200)
        r.send_header("Content-Type", "text/event-stream")
        r.end_headers()
        r.wfile.write(b'event: chunk\ndata: {"audio": "YQ=="}\n\n')
        r.wfile.flush()
        assert release.wait(3)
        r.wfile.write(b'event: complete\ndata: {"is_final":true,"audio":"Yg=="}\n\n')

    with endpoint(handle) as url:
        stream = GnaniTTS(api_key="unit", base_url=url).stream("speak")
        assert next(stream) == b"a"
        release.set()
        assert list(stream) == [b"b"]
    assert requests == ["/api/v1/tts/sse"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body,message",
    [
        (b'event: chunk\ndata: {"audio":"YQ=="}\n\n', "before its complete"),
        (
            b'event: error\ndata: {"type":"error","message":"bad speed"}\n\n',
            "bad speed",
        ),
    ],
)
async def test_async_sse_requires_terminal_event(body, message):
    def handle(r):
        r.send_response(200)
        r.end_headers()
        r.wfile.write(body)

    with endpoint(handle) as url:
        async with aclosing(
            GnaniTTS(api_key="unit", base_url=url).astream("speak")
        ) as stream:
            with pytest.raises(GnaniStreamError, match=message):
                _ = [item async for item in stream]


def test_tts_hinglish_rate_limit():
    requests = []

    def handle(r):
        requests.append(json.loads(r.payload))
        r.send_response(429)
        r.end_headers()

    with endpoint(handle) as url, pytest.raises(httpx.HTTPStatusError) as failure:
        GnaniTTS(api_key="unit", base_url=url, language="hi-en").invoke("Namaste")
    assert failure.value.response.status_code == 429
    assert len(requests) == 1 and requests[0]["language"] == "hi-en"


@pytest.mark.asyncio
async def test_prisma_websocket_headers_controls_and_events():
    recorded = []

    async def provider(ws):
        recorded.extend([ws.request.path, ws.request.headers])
        await ws.send('{"type":"connected"}')
        recorded.extend(
            [await ws.recv(), json.loads(await ws.recv()), json.loads(await ws.recv())]
        )
        for data in [
            {"type": "settings_updated"},
            {"type": "speech_start", "utterance_id": 1},
            {"type": "transcript", "text": "done", "detected_language_code": "hi-IN"},
        ]:
            await ws.send(json.dumps(data))

    async with serve(provider, "127.0.0.1", 0) as server:
        url = "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
        stt = GnaniSTT(
            api_key="unit",
            base_url=url,
            model="prisma-v3.0",
            language_code="indic-auto",
            keyterms=["नमस्ते"],
            speaker_names=["Anita"],
            previous_text="पहले शब्द",
        )
        async with stt.realtime(min_silence_ms=300) as session:
            await session.send_audio(bytes(1024))
            await session.update_settings(format="codemix")
            await session.commit()
            events = [event async for event in session]
    assert [e.type for e in events] == [
        "settings_updated",
        "speech_start",
        "transcript",
    ]
    path, headers, frame, update, commit = recorded
    assert path == "/stt/v3/stream" and json.loads(headers["keyterms"]) == ["नमस्ते"]
    assert (
        headers["previous_text"].encode("latin-1").decode() == "पहले शब्द"
        and headers["x-min-silence-ms"] == "300"
    )
    assert (
        frame == bytes(1024)
        and update["format"] == "codemix"
        and commit == {"type": "commit"}
    )


@pytest.mark.asyncio
async def test_timbre_premature_close_and_consumer_cancellation():
    closed = asyncio.Event()

    async def provider(ws):
        await ws.recv()
        await ws.send(
            json.dumps(
                {
                    "type": "audio",
                    "data": {"audio": base64.b64encode(b"sample").decode()},
                }
            )
        )
        await ws.close()
        closed.set()

    async with serve(provider, "127.0.0.1", 0) as server:
        url = "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
        tts = GnaniTTS(api_key="unit", base_url=url)
        async with aclosing(tts.realtime("hi")) as chunks:
            assert await anext(chunks) == b"sample"
            with pytest.raises(GnaniStreamError, match="before its complete"):
                await anext(chunks)
        await asyncio.wait_for(closed.wait(), 2)


@pytest.mark.asyncio
async def test_composed_tts_speaks_phrases_before_upstream_finishes():
    from langchain_core.runnables import RunnableGenerator

    heard = asyncio.Event()
    requests = []

    def handle(r):
        body = json.loads(r.payload)
        requests.append((body["text"], body["audio_config"]["container"]))
        r.send_response(200)
        r.end_headers()
        r.wfile.write(
            b'event: chunk\ndata: {"audio":"YQ=="}\n\nevent: complete\ndata: {"is_final":true}\n\n'
        )

    async def words(inputs):
        async for _ in inputs:
            yield "First "
            yield "phrase."
            await heard.wait()
            yield "Last phrase"

    with endpoint(handle) as url:
        chain = RunnableGenerator(words) | GnaniTTS(api_key="unit", base_url=url)
        async with aclosing(chain.astream("question")) as chunks:
            assert await asyncio.wait_for(anext(chunks), 2) == b"a"
            heard.set()
            assert [part async for part in chunks] == [b"a"]
    assert requests == [("First phrase.", "raw"), ("Last phrase", "raw")]
