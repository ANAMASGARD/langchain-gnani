from unittest.mock import Mock

import pytest
from gnani.stt import APIError

from langchain_gnani import GnaniBatchSTT


def response(status, payload):
    return Mock(status_code=status, json=lambda: payload, text=str(payload), headers={})


def test_partial_job_preserves_both_files(monkeypatch):
    def control(method, url, **kwargs):
        if url.endswith("/files"):
            return response(
                200,
                {
                    "data": [
                        {
                            "file_id": "a",
                            "original_path": "a.wav",
                            "status": "COMPLETED",
                            "transcript_url": "https://storage.invalid/t",
                        },
                        {
                            "file_id": "b",
                            "original_path": "b.wav",
                            "status": "FAILED",
                            "error_message": "bad audio",
                        },
                    ]
                },
            )
        return response(200, {"job_id": "job", "status": "PARTIAL_FAILURE"})

    monkeypatch.setattr("requests.request", control)
    download = Mock(
        return_value=response(
            200,
            {
                "full_transcript": "hello",
                "segments": [
                    {"start_time": 0, "end_time": 1, "text": "hello", "speaker_id": 1}
                ],
            },
        )
    )
    monkeypatch.setattr("requests.get", download)
    batch = GnaniBatchSTT(api_key="private-test-key")
    files = batch.get_job("job").wait().files()
    assert files[0].text == "hello" and files[0].segments[0].speaker == 1
    assert not files[1].ok and files[1].error == "bad audio"
    assert "headers" not in download.call_args.kwargs


def test_ambiguous_job_creation_is_not_replayed(monkeypatch):
    post = Mock(return_value=response(503, {}))
    monkeypatch.setattr("requests.request", post)
    with pytest.raises(APIError):
        GnaniBatchSTT(api_key="unit").create_job([("clip.wav", b"clip")])
    assert post.call_count == 1


@pytest.mark.asyncio
async def test_async_job_can_be_resumed_and_cancelled(monkeypatch):
    def control(method, url, **kwargs):
        return response(
            200,
            {
                "job_id": "one",
                "status": "CANCELLED" if url.endswith("/cancel") else "CREATED",
            },
        )

    monkeypatch.setattr("requests.request", control)
    client = GnaniBatchSTT(api_key="unit")
    job = await client.aget_job("one")
    await job.cancel(reason="user requested")
    assert job.status == "CANCELLED"
