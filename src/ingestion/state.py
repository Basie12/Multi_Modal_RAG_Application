# -*- coding: utf-8 -*-
"""Job state shared between the API and workers.

The API returns 202 and a job id; a worker does the work in another
process. Something outside both must hold the state or the client has
nothing to poll. Redis is that something; Postgres takes over in Phase 3.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from config.settings import settings
from logger.custom_logger import CustomLogger

logger = CustomLogger().get_logger(__name__)

JOB_TTL_SECONDS = 7 * 24 * 3600


class JobState(str, Enum):
    UPLOADED = "uploaded"
    VALIDATING = "validating"
    DEDUPLICATED = "deduplicated"
    PARSING = "parsing"
    CHUNKING = "chunking"
    ENRICHING = "enriching"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    READY = "ready"
    PARTIAL = "partial"
    FAILED = "failed"
    REJECTED = "rejected"

    @property
    def is_terminal(self) -> bool:
        return self in (
            JobState.READY, JobState.PARTIAL, JobState.DEDUPLICATED,
            JobState.FAILED, JobState.REJECTED,
        )

    @property
    def progress_hint(self) -> int:
        return {
            JobState.UPLOADED: 5, JobState.VALIDATING: 10, JobState.PARSING: 30,
            JobState.CHUNKING: 55, JobState.ENRICHING: 65, JobState.EMBEDDING: 80,
            JobState.INDEXING: 95, JobState.READY: 100, JobState.PARTIAL: 100,
            JobState.DEDUPLICATED: 100, JobState.FAILED: 100, JobState.REJECTED: 100,
        }.get(self, 0)


class JobRecord(BaseModel):
    job_id: str
    tenant_id: str
    document_id: str
    version_id: str
    state: JobState = JobState.UPLOADED
    progress_pct: int = 0
    pages_done: int = 0
    pages_total: int = 0
    chunks_indexed: int = 0
    error_code: Optional[str] = None
    error_detail: Optional[str] = None
    attempts: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: Optional[str] = None

    def touch(self, state: Optional[JobState] = None, **fields: Any) -> None:
        if state is not None:
            self.state = state
            self.progress_pct = state.progress_hint
            if state.is_terminal:
                self.finished_at = datetime.now(timezone.utc).isoformat()
        for k, v in fields.items():
            if hasattr(self, k):
                setattr(self, k, v)
        self.updated_at = datetime.now(timezone.utc).isoformat()


class JobStore:
    """Redis when available, in-process memory when not."""

    _memory: dict[str, str] = {}

    def __init__(self, redis_url: Optional[str] = None):
        self._redis = None
        url = redis_url or settings.redis_url
        if url:
            try:
                import redis
                self._redis = redis.Redis.from_url(url, decode_responses=True)
                self._redis.ping()
                logger.info("job_store_backend", backend="redis")
            except Exception as exc:
                logger.warning("job_store_redis_unavailable", error=str(exc),
                               note="in-process memory; not visible across processes")
                self._redis = None
        else:
            logger.info("job_store_backend", backend="memory")

    @staticmethod
    def _key(job_id: str) -> str:
        return f"job:{job_id}"

    def put(self, record: JobRecord) -> None:
        payload = record.model_dump_json()
        if self._redis:
            self._redis.setex(self._key(record.job_id), JOB_TTL_SECONDS, payload)
        else:
            self._memory[self._key(record.job_id)] = payload

    def get(self, job_id: str) -> Optional[JobRecord]:
        raw = (self._redis.get(self._key(job_id)) if self._redis
               else self._memory.get(self._key(job_id)))
        return JobRecord(**json.loads(raw)) if raw else None

    def update(self, job_id: str, state: Optional[JobState] = None, **fields: Any):
        record = self.get(job_id)
        if record is None:
            logger.warning("job_update_missing", job_id=job_id)
            return None
        record.touch(state, **fields)
        self.put(record)
        return record

    def wait_for_terminal(self, job_id: str, timeout: float = 300.0,
                          interval: float = 0.5) -> Optional[JobRecord]:
        """Tests and CLI only — never call from a request handler."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.get(job_id)
            if r and r.state.is_terminal:
                return r
            time.sleep(interval)
        return self.get(job_id)


_store: Optional[JobStore] = None


def get_job_store() -> JobStore:
    global _store
    if _store is None:
        _store = JobStore()
    return _store
