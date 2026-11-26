# -*- coding: utf-8 -*-
"""
src/ingestion/pipeline.py

Parse -> chunk -> embed -> index.

Synchronous today. In Phase 3 this same sequence is dispatched as queued
tasks with per-page fan-out; the stage boundaries and the state machine
below are already shaped for that, so the move is a change of executor
rather than a rewrite.

Document-level deduplication is here rather than later because it is the
cheapest possible win: re-uploading an identical PDF should cost one hash,
not a full re-parse.
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from enum import Enum
from pathlib import Path
from typing import Optional

from config.settings import settings
from exception.custom_exception import DocumentPortalException
from logger.custom_logger import CustomLogger, bind_context, clear_context
from src.core.context import IngestContext, UserContext, single_tenant
from src.core.models import ParseResult
from src.ingestion.embedder import CachedEmbedder, build_embedder
from src.parsing import ComplexPDFParser
from src.repositories.qdrant_repo import QdrantRepository

logger = CustomLogger().get_logger(__name__)


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 of a file's bytes, streamed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


class JobState(str, Enum):
    """Ingestion states, matching the design document.

    DEDUPLICATED and PARTIAL are the two that matter operationally: the
    first avoids redundant work entirely, the second keeps a document
    searchable when a handful of pages fail rather than discarding it.
    """

    UPLOADED = "uploaded"
    VALIDATING = "validating"
    DEDUPLICATED = "deduplicated"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    READY = "ready"
    PARTIAL = "partial"
    FAILED = "failed"
    REJECTED = "rejected"


class IngestionResult:
    """Outcome of one ingestion run."""

    def __init__(
        self,
        job_id: str,
        state: JobState,
        ctx: IngestContext,
        parse_result: Optional[ParseResult] = None,
        chunks_indexed: int = 0,
        cache_hit_rate: float = 0.0,
        elapsed: float = 0.0,
        error: Optional[str] = None,
    ):
        self.job_id = job_id
        self.state = state
        self.ctx = ctx
        self.parse_result = parse_result
        self.chunks_indexed = chunks_indexed
        self.cache_hit_rate = cache_hit_rate
        self.elapsed = elapsed
        self.error = error

    @property
    def ok(self) -> bool:
        return self.state in (JobState.READY, JobState.PARTIAL, JobState.DEDUPLICATED)

    def summary(self) -> str:
        if self.state == JobState.DEDUPLICATED:
            return f"[{self.state.value}] already indexed — no work done"
        if self.error:
            return f"[{self.state.value}] {self.error}"
        parsed = self.parse_result
        return (
            f"[{self.state.value}] {self.chunks_indexed} chunks indexed "
            f"from {parsed.page_count if parsed else 0} pages "
            f"(cache {self.cache_hit_rate:.0%}) in {self.elapsed:.1f}s"
        )


class IngestionPipeline:
    """Runs a document from file to searchable index."""

    def __init__(
        self,
        repository: Optional[QdrantRepository] = None,
        embedder: Optional[CachedEmbedder] = None,
        offline: bool = False,
        figure_store=None,
    ):
        self.embedder = embedder or build_embedder(offline=offline)
        self.repository = repository or QdrantRepository()
        self._collection_ready = False
        # With object storage configured (the compose stacks set S3_BUCKET),
        # figure images go there: the API that answers and the worker that
        # parses do not share a disk. Without it, chunks keep local paths.
        if figure_store is None and os.getenv("S3_BUCKET"):
            from src.repositories.object_store import get_object_store
            figure_store = get_object_store()
        self.figure_store = figure_store

    def _ensure_collection(self) -> None:
        if not self._collection_ready:
            self.repository.ensure_collection(
                dimension=self.embedder.dimension,
                with_sparse=self.embedder.supports_sparse,
            )
            self._collection_ready = True

    # ------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------

    def ingest(
        self,
        pdf_path: str | Path,
        ctx: Optional[IngestContext] = None,
        skip_if_indexed: bool = True,
        save_parse_output: bool = True,
    ) -> IngestionResult:
        """Ingest one PDF."""
        started = time.perf_counter()
        job_id = str(uuid.uuid4())
        pdf_path = Path(pdf_path)

        ctx = ctx or single_tenant(
            document_id=pdf_path.stem,
            version_id=f"{pdf_path.stem}_v1",
        )

        bind_context(job_id=job_id, document_id=ctx.document_id)

        try:
            logger.info(
                "ingestion_started",
                state=JobState.VALIDATING.value,
                pdf_path=str(pdf_path),
            )

            if not pdf_path.exists():
                return self._fail(
                    job_id, ctx, JobState.REJECTED, "file not found", started
                )

            self._ensure_collection()

            # --- Deduplicate on the file's bytes, before any parsing ---
            # Hashing takes milliseconds; parsing (and OCR) can take minutes.
            content_sha256 = file_sha256(pdf_path)
            ctx = ctx.model_copy(update={"content_sha256": content_sha256})

            existing = (
                self._already_indexed(ctx, content_sha256) if skip_if_indexed else None
            )
            if existing:
                elapsed = time.perf_counter() - started
                logger.info(
                    "ingestion_deduplicated",
                    state=JobState.DEDUPLICATED.value,
                    content_sha256=content_sha256[:16],
                    existing_document_id=existing,
                )
                return IngestionResult(
                    job_id, JobState.DEDUPLICATED, ctx, elapsed=elapsed
                )

            # --- Parse ---
            logger.info("ingestion_stage", state=JobState.PARSING.value)
            parser = ComplexPDFParser(pdf_path=pdf_path)
            parse_result = parser.parse(save_output=save_parse_output)

            if not parse_result.chunks:
                return self._fail(
                    job_id, ctx, JobState.FAILED, "no chunks produced", started
                )

            self._publish_figures(parse_result.chunks, ctx)

            # --- Embed ---
            logger.info(
                "ingestion_stage",
                state=JobState.EMBEDDING.value,
                chunks=len(parse_result.chunks),
                model=self.embedder.name,
            )
            dense, sparse = self.embedder.embed_chunks(parse_result.chunks)

            # --- Index ---
            logger.info("ingestion_stage", state=JobState.INDEXING.value)
            indexed = self.repository.upsert_chunks(
                chunks=parse_result.chunks,
                dense_vectors=dense,
                sparse_vectors=sparse,
                ctx=ctx,
            )

            # A changed file under an existing document_id replaces the old
            # version. The new chunks are already written, so the document is
            # never missing from search; now drop everything else.
            self.repository.delete_stale_versions(
                tenant_id=ctx.tenant_id,
                workspace_id=ctx.workspace_id,
                document_id=ctx.document_id,
                keep_content_sha256=content_sha256,
            )

            # Pages that failed OCR leave the document searchable but flagged.
            failed_pages = sum(
                1
                for p in parse_result.pages
                if p.ocr_applied and p.ocr_text.startswith("[OCR_")
            )
            state = JobState.PARTIAL if failed_pages else JobState.READY

            elapsed = time.perf_counter() - started
            result = IngestionResult(
                job_id,
                state,
                ctx,
                parse_result,
                chunks_indexed=indexed,
                cache_hit_rate=self.embedder.hit_rate,
                elapsed=elapsed,
            )

            logger.info(
                "ingestion_completed",
                state=state.value,
                chunks_indexed=indexed,
                failed_pages=failed_pages,
                cache_hit_rate=round(self.embedder.hit_rate, 3),
                elapsed_seconds=round(elapsed, 2),
            )
            return result

        except DocumentPortalException as exc:
            return self._fail(job_id, ctx, JobState.FAILED, str(exc), started)
        except Exception as exc:
            logger.exception("ingestion_failed", error=str(exc))
            return self._fail(job_id, ctx, JobState.FAILED, str(exc), started)
        finally:
            clear_context()

    # ------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------

    def _publish_figures(self, chunks, ctx: IngestContext) -> None:
        """Upload each figure image and point its chunk at the s3:// copy.
        A failed upload leaves the local path: the figure's caption is still
        indexed, only the image is unavailable to the API."""
        if self.figure_store is None:
            return
        uploaded = 0
        for chunk in chunks:
            path = chunk.metadata.get("image_uri")
            if chunk.content_type != "image" or not path or str(path).startswith("s3://"):
                continue
            key = self.figure_store.artifact_key(
                ctx.tenant_id, ctx.version_id, f"figures/{Path(path).name}"
            )
            try:
                chunk.metadata["image_uri"] = self.figure_store.put_file_at(
                    path, key, "image/png"
                )
                uploaded += 1
            except Exception as exc:
                logger.warning("figure_upload_failed", path=str(path), error=str(exc))
        logger.info("figures_published", figures=uploaded)

    def _already_indexed(self, ctx: IngestContext, content_sha256: str) -> Optional[str]:
        """document_id already holding a file with these exact bytes, or None.

        Scoped to the tenant *and* workspace: a file indexed in another
        workspace is not visible to this one, so it must be indexed again.
        Matches on content, not name, so a revised label saved under the
        same file name is re-indexed, and the same file under a new name is
        not. A failed lookup means "not indexed": a wasted re-index is
        cheaper than a silently skipped document.
        """
        try:
            probe = UserContext(
                tenant_id=ctx.tenant_id, workspace_ids=[ctx.workspace_id]
            )
            return self.repository.find_document_by_content(probe, content_sha256)
        except Exception as exc:
            logger.warning("dedupe_check_failed", error=str(exc))
            return None

    def _fail(
        self,
        job_id: str,
        ctx: IngestContext,
        state: JobState,
        error: str,
        started: float,
    ) -> IngestionResult:
        logger.warning("ingestion_terminal", state=state.value, error=error)
        return IngestionResult(
            job_id, state, ctx, error=error, elapsed=time.perf_counter() - started
        )

    # ------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------

    def ingest_directory(
        self, directory: str | Path, pattern: str = "*.pdf", skip_if_indexed: bool = True
    ) -> list[IngestionResult]:
        """Ingest every matching file. One failure does not stop the rest.
        skip_if_indexed=False re-parses unchanged files (after a parser change)."""
        paths = sorted(Path(directory).glob(pattern))
        logger.info("batch_ingestion_started", files=len(paths))

        results = []
        for path in paths:
            results.append(
                self.ingest(
                    path,
                    ctx=single_tenant(
                        document_id=path.stem, version_id=f"{path.stem}_v1"
                    ),
                    skip_if_indexed=skip_if_indexed,
                )
            )

        logger.info(
            "batch_ingestion_completed",
            total=len(results),
            succeeded=sum(1 for r in results if r.ok),
        )
        return results


if __name__ == "__main__":
    pipeline = IngestionPipeline()
    # The corpus: every label PDF in data/fda/pdf (Keytruda, Eliquis, Xarelto).
    for result in pipeline.ingest_directory(settings.data_dir):
        print()
        print(result.summary())