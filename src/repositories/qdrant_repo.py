# -*- coding: utf-8 -*-
"""
src/repositories/qdrant_repo.py

The only module permitted to hold a Qdrant client.

Every search goes through `search()`, which builds the tenant filter
itself from a UserContext. There is no public method that accepts a raw
filter, and `_require_tenant_filter` raises if one is ever constructed
without a tenant clause. That check is the difference between an
isolation guarantee and an isolation convention.

Add an import-lint rule forbidding `from qdrant_client import` outside
this module, and the guarantee becomes structural.
"""

from __future__ import annotations

import uuid
from typing import Any, Iterable, Optional

from qdrant_client import QdrantClient, models

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.core.context import IngestContext, UserContext

logger = CustomLogger().get_logger(__name__)

DENSE = "dense"
SPARSE = "sparse"

# uuid5 namespace so point IDs are stable across re-ingestion.
POINT_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


class TenantFilterMissing(RuntimeError):
    """Raised when a search would run without tenant scoping."""


def point_id(
    tenant_id: str, workspace_id: str, version_id: str, page_no: int, chunk_no: int
) -> str:
    """Deterministic point ID, unique per tenant and workspace.

    Re-indexing the same chunk in the same scope upserts in place rather
    than creating a duplicate, which makes ingestion safely retryable.

    Tenant and workspace must be part of the ID. `version_id` is derived from
    the file name (and content hash), so the same label ingested by two
    tenants, or into two workspaces of one tenant, gets the same version_id;
    without them, the second upsert would replace the first scope's points
    and re-stamp them as its own, silently emptying the first one's index.
    """
    if not tenant_id or not workspace_id:
        raise ValueError("point_id requires a tenant_id and a workspace_id")
    return str(
        uuid.uuid5(
            POINT_NAMESPACE,
            f"{tenant_id}|{workspace_id}|{version_id}|{page_no}|{chunk_no}",
        )
    )


class QdrantRepository:
    """Vector storage and retrieval, tenant-scoped by construction."""

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        collection: Optional[str] = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.collection = collection or settings.qdrant_collection
        self._client = client or QdrantClient(
            url=url or settings.qdrant_url,
            api_key=api_key or settings.qdrant_api_key,
        )

    # ------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------

    def ensure_collection(
        self, dimension: int, with_sparse: bool = True, recreate: bool = False
    ) -> None:
        """Create the collection and its payload indexes if absent."""
        exists = self._client.collection_exists(self.collection)

        if exists and recreate:
            logger.warning("collection_recreating", collection=self.collection)
            self._client.delete_collection(self.collection)
            exists = False

        if not exists:
            try:
                self._client.create_collection(
                    collection_name=self.collection,
                    vectors_config={
                        DENSE: models.VectorParams(
                            size=dimension, distance=models.Distance.COSINE
                        )
                    },
                    sparse_vectors_config=(
                        {SPARSE: models.SparseVectorParams()} if with_sparse else None
                    ),
                )
                logger.info(
                    "collection_created",
                    collection=self.collection,
                    dimension=dimension,
                    sparse=with_sparse,
                )
            except Exception as exc:
                # Two workers starting on an empty index both see "absent" and
                # both create it; the second gets 409 "already exists". That is
                # the outcome it wanted, so continue (and check the width the
                # winner chose) instead of failing the ingest job.
                if not _already_exists(exc):
                    raise
                logger.info("collection_created_concurrently", collection=self.collection)
                exists = True

        if exists:
            # A collection's vector size is fixed at creation. Changing
            # EMBEDDING_MODEL without recreating it leaves every query
            # failing at 400 while health checks stay green — fail loudly
            # here instead, at startup, where it is diagnosable.
            info = self._client.get_collection(self.collection)
            actual = info.config.params.vectors[DENSE].size
            if actual != dimension:
                raise ValueError(
                    f"Collection '{self.collection}' was built at {actual} "
                    f"dimensions but the configured embedder produces "
                    f"{dimension}. Recreate the collection and re-ingest, "
                    f"or set EMBEDDING_MODEL back to the one that built it."
                )

        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        """Index every filtered field.

        Without these, filtered HNSW search degrades badly at scale — the
        filter is applied but the index cannot be used to accelerate it.
        """
        specs: list[tuple[str, Any]] = [
            # is_tenant physically co-locates a tenant's points on disk, so
            # a filtered search touches only that tenant's region.
            ("tenant_id", models.KeywordIndexParams(type="keyword", is_tenant=True)),
            ("workspace_id", models.PayloadSchemaType.KEYWORD),
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("version_id", models.PayloadSchemaType.KEYWORD),
            ("acl_principals", models.PayloadSchemaType.KEYWORD),
            ("content_type", models.PayloadSchemaType.KEYWORD),
            ("content_sha256", models.PayloadSchemaType.KEYWORD),
            ("is_current", models.PayloadSchemaType.BOOL),
            ("effective_from", models.PayloadSchemaType.INTEGER),
            ("page_no", models.PayloadSchemaType.INTEGER),
        ]

        for field, schema in specs:
            try:
                self._client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as exc:
                # Already-exists is the common case and is not an error.
                logger.debug("payload_index_skipped", field=field, error=str(exc))

    # ------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------

    def upsert_chunks(
        self,
        chunks: list,
        dense_vectors: list[list[float]],
        sparse_vectors: list,
        ctx: IngestContext,
        batch_size: int = 128,
    ) -> int:
        """Write chunks with tenancy stamped onto every payload."""
        if not (len(chunks) == len(dense_vectors)):
            raise ValueError("chunk and vector counts differ")

        tenancy = ctx.payload_fields()
        points: list[models.PointStruct] = []

        for i, chunk in enumerate(chunks):
            vector: dict[str, Any] = {DENSE: dense_vectors[i]}

            sparse = sparse_vectors[i] if i < len(sparse_vectors) else None
            if sparse is not None and len(sparse):
                vector[SPARSE] = models.SparseVector(
                    indices=sparse.indices, values=sparse.values
                )

            points.append(
                models.PointStruct(
                    id=point_id(
                        ctx.tenant_id, ctx.workspace_id, ctx.version_id,
                        chunk.page_number, chunk.chunk_no,
                    ),
                    vector=vector,
                    payload={
                        **tenancy,
                        "chunk_id": f"{ctx.version_id}:{chunk.chunk_no}",
                        "chunk_no": chunk.chunk_no,
                        "page_no": chunk.page_number,
                        "content_type": chunk.content_type.value,
                        "section_ref": chunk.section_ref,
                        "chunk_sha256": chunk.chunk_sha256,
                        "token_estimate": chunk.token_estimate,
                        "text": chunk.text,
                        **chunk.metadata,
                    },
                )
            )

        for start in range(0, len(points), batch_size):
            self._client.upsert(
                collection_name=self.collection,
                points=points[start : start + batch_size],
                wait=True,
            )

        logger.info(
            "chunks_upserted",
            count=len(points),
            document_id=ctx.document_id,
            version_id=ctx.version_id,
        )
        return len(points)

    # ------------------------------------------------------------
    # Filters
    # ------------------------------------------------------------

    @staticmethod
    def _build_filter(
        ctx: UserContext,
        content_types: Optional[list[str]] = None,
        document_ids: Optional[list[str]] = None,
        current_only: bool = True,
    ) -> models.Filter:
        """Construct the access filter. The only place this happens."""
        must: list[Any] = [
            models.FieldCondition(
                key="tenant_id", match=models.MatchValue(value=ctx.tenant_id)
            )
        ]

        if ctx.workspace_ids:
            must.append(
                models.FieldCondition(
                    key="workspace_id", match=models.MatchAny(any=ctx.workspace_ids)
                )
            )
        if current_only:
            must.append(
                models.FieldCondition(
                    key="is_current", match=models.MatchValue(value=True)
                )
            )
        if content_types:
            must.append(
                models.FieldCondition(
                    key="content_type", match=models.MatchAny(any=content_types)
                )
            )
        if document_ids:
            must.append(
                models.FieldCondition(
                    key="document_id", match=models.MatchAny(any=document_ids)
                )
            )
        if ctx.as_of is not None:
            must.append(
                models.FieldCondition(
                    key="effective_from", range=models.Range(lte=ctx.as_of)
                )
            )

        return models.Filter(must=must)

    @staticmethod
    def _require_tenant_filter(query_filter: Optional[models.Filter]) -> models.Filter:
        """Reject any search that is not tenant-scoped.

        A search without this clause returns other tenants' documents and
        looks entirely normal doing it, so the failure has to be loud.
        """
        if query_filter is None or not query_filter.must:
            raise TenantFilterMissing("search attempted without a tenant filter")

        has_tenant = any(
            getattr(c, "key", None) == "tenant_id" for c in query_filter.must
        )
        if not has_tenant:
            raise TenantFilterMissing("filter present but missing tenant_id clause")

        return query_filter

    # ------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------

    def search(
        self,
        ctx: UserContext,
        dense_vector: list[float],
        sparse_vector: Any = None,
        limit: int = 10,
        candidate_limit: Optional[int] = None,
        content_types: Optional[list[str]] = None,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """Hybrid search: dense + sparse prefetch fused with RRF.

        Both branches carry the same filter and execute in one round trip,
        so the two halves cannot drift out of sync on permissions.
        """
        query_filter = self._require_tenant_filter(
            self._build_filter(ctx, content_types, document_ids)
        )
        candidates = candidate_limit or max(limit * 5, settings.dense_top_k)

        use_sparse = sparse_vector is not None and len(sparse_vector)

        if use_sparse:
            response = self._client.query_points(
                collection_name=self.collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using=DENSE,
                        filter=query_filter,
                        limit=candidates,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=sparse_vector.indices,
                            values=sparse_vector.values,
                        ),
                        using=SPARSE,
                        filter=query_filter,
                        limit=candidates,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:
            response = self._client.query_points(
                collection_name=self.collection,
                query=dense_vector,
                using=DENSE,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )

        return [
            {"id": p.id, "score": p.score, **(p.payload or {})}
            for p in response.points
        ]

    def find_document_by_content(
        self, ctx: UserContext, content_sha256: str
    ) -> Optional[str]:
        """document_id of a current document in the caller's scope whose
        source file has this SHA-256, or None.

        This is the ingestion dedupe check: identical bytes are indexed once
        per tenant, whatever file name they arrive under.
        """
        query_filter = self._require_tenant_filter(self._build_filter(ctx))
        query_filter.must.append(
            models.FieldCondition(
                key="content_sha256", match=models.MatchValue(value=content_sha256)
            )
        )
        points, _ = self._client.scroll(
            collection_name=self.collection,
            scroll_filter=query_filter,
            limit=1,
            with_payload=["document_id"],
            with_vectors=False,
        )
        return points[0].payload.get("document_id") if points else None

    def count(self, ctx: Optional[UserContext] = None) -> int:
        """Point count, tenant-scoped when a context is supplied."""
        query_filter = (
            self._require_tenant_filter(self._build_filter(ctx)) if ctx else None
        )
        return self._client.count(
            collection_name=self.collection,
            count_filter=query_filter,
            exact=True,
        ).count

    # ------------------------------------------------------------
    # Versioning and deletion
    # ------------------------------------------------------------

    def set_version_current(
        self, tenant_id: str, version_id: str, is_current: bool
    ) -> None:
        """Flip a version's visibility. Half of the atomic cutover.

        Scoped to the tenant: version_ids are not unique across tenants
        (they derive from file names), so an unscoped flip would change
        another tenant's documents.
        """
        if not tenant_id:
            raise TenantFilterMissing("set_version_current requires a tenant_id")
        self._client.set_payload(
            collection_name=self.collection,
            payload={"is_current": is_current},
            points=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id", match=models.MatchValue(value=tenant_id)
                    ),
                    models.FieldCondition(
                        key="version_id", match=models.MatchValue(value=version_id)
                    ),
                ]
            ),
            wait=True,
        )
        logger.info(
            "version_visibility_set",
            tenant_id=tenant_id,
            version_id=version_id,
            is_current=is_current,
        )

    def delete_stale_versions(
        self,
        tenant_id: str,
        workspace_id: str,
        document_id: str,
        keep_content_sha256: str,
    ) -> None:
        """Delete a document's chunks that came from any other source file.

        Called after a changed file has been indexed under the same
        document_id, so the old text stops being searchable. Scoped to the
        tenant and workspace: the same file name elsewhere is untouched. Chunks written
        before content hashes were stored have none, and are removed too.
        Runs after the new chunks are written, so the document is never
        absent from search.
        """
        if not tenant_id:
            raise TenantFilterMissing("delete_stale_versions requires a tenant_id")
        self._client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id", match=models.MatchValue(value=tenant_id)
                    ),
                    models.FieldCondition(
                        key="workspace_id", match=models.MatchValue(value=workspace_id)
                    ),
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    ),
                ],
                must_not=[
                    models.FieldCondition(
                        key="content_sha256",
                        match=models.MatchValue(value=keep_content_sha256),
                    )
                ],
            ),
            wait=True,
        )
        logger.info(
            "stale_versions_deleted",
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            document_id=document_id,
            kept_content_sha256=keep_content_sha256[:16],
        )

    def delete_document(self, tenant_id: str, document_id: str) -> None:
        """Hard delete every chunk of a document, scoped to its tenant."""
        self._client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id", match=models.MatchValue(value=tenant_id)
                    ),
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    ),
                ]
            ),
            wait=True,
        )
        logger.info(
            "document_deleted", tenant_id=tenant_id, document_id=document_id
        )


def _already_exists(exc: Exception) -> bool:
    """Qdrant's answer to creating a collection that is already there
    (HTTP 409 over REST; ALREADY_EXISTS over gRPC)."""
    status = getattr(exc, "status_code", None)
    return status == 409 or "already exists" in str(exc).lower()
