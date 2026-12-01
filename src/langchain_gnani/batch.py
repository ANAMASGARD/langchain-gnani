"""Provider batch jobs, kept separate from LangChain Runnable.batch()."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from gnani.stt import (
    AsyncBatchJob,
    AsyncBatchResult,
    AsyncGnaniSTTBatchClient,
    GnaniSTTBatchClient,
)

from ._common import DEFAULT_BASE_URL


class GnaniBatchSTT(GnaniSTTBatchClient):
    """Sync and async access to Prisma jobs and their per-file transcript results.

    create_job(), get_job() and list_jobs() return SDK job handles. Each handle
    can start, wait, cancel, refresh and fetch files. Use the a-prefixed methods
    for async handles and await their operations.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = 60,
        upload_timeout: int = 600,
    ) -> None:
        super().__init__(
            api_key, base_url=base_url, timeout=timeout, upload_timeout=upload_timeout
        )
        self._async_client = AsyncGnaniSTTBatchClient(
            api_key, base_url=base_url, timeout=timeout, upload_timeout=upload_timeout
        )

    async def acreate_job(
        self, files: Any, language_code: str = "en-IN", **options: Any
    ) -> AsyncBatchJob:
        return await self._async_client.create_job(files, language_code, **options)

    async def aget_job(self, job_id: str) -> AsyncBatchJob:
        return await self._async_client.get_job(job_id)

    def alist_jobs(
        self, *, status: str | None = None, limit: int = 20
    ) -> AsyncIterator[AsyncBatchJob]:
        return self._async_client.list_jobs(status=status, limit=limit)

    async def atranscribe(
        self, files: Any, language_code: str = "en-IN", **options: Any
    ) -> AsyncBatchResult:
        return await self._async_client.transcribe(files, language_code, **options)
