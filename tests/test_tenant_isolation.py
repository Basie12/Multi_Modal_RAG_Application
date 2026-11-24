"""Cross-tenant isolation in the Qdrant repository.

Two tenants ingest the *same* contract under the same file name, which gives
them the same document_id and version_id. Every test checks that neither
tenant can see, overwrite, or change the other's chunks.

Runs against an in-memory Qdrant, so no server or network is needed.
"""

from dataclasses import dataclass

import pytest
from qdrant_client import QdrantClient

from src.core.context import IngestContext, UserContext
from src.core.models import Chunk, ContentType
from src.repositories.qdrant_repo import QdrantRepository, TenantFilterMissing, point_id

A, B = "tenant_A", "tenant_B"
WS = "ws_default"
DOC, VERSION = "eliquis", "eliquis_abc123"
N = 3


@dataclass
class Sparse:
    """Minimal stand-in for fastembed's sparse embedding."""

    indices: list[int]
    values: list[float]

    def __len__(self) -> int:
        return len(self.indices)


def _chunks() -> list[Chunk]:
    return [
        Chunk(chunk_no=i, page_number=1, content_type=ContentType.TEXT,
              text=f"ARTICLE {i}. clause text", token_estimate=4, chunk_sha256=f"sha{i}")
        for i in range(N)
    ]


def _dense() -> list[list[float]]:
    return [[1.0, 0.0, 0.0, float(i)] for i in range(N)]


def _sparse() -> list[Sparse]:
    return [Sparse(indices=[i, 10], values=[1.0, 0.5]) for i in range(N)]


def _ingest(repo: QdrantRepository, tenant: str) -> None:
    ctx = IngestContext(tenant_id=tenant, workspace_id=WS, document_id=DOC, version_id=VERSION)
    repo.upsert_chunks(chunks=_chunks(), dense_vectors=_dense(), sparse_vectors=_sparse(), ctx=ctx)


def _user(tenant: str) -> UserContext:
    return UserContext(tenant_id=tenant, workspace_ids=[WS])


@pytest.fixture
def repo() -> QdrantRepository:
    r = QdrantRepository(client=QdrantClient(":memory:"), collection="isolation")
    r.ensure_collection(dimension=4, with_sparse=True)
    return r


@pytest.fixture
def both(repo: QdrantRepository) -> QdrantRepository:
    _ingest(repo, A)
    _ingest(repo, B)
    return repo


# ------------------------------------------------------------
# Point IDs
# ------------------------------------------------------------


def test_point_id_differs_across_tenants():
    assert point_id(A, WS, VERSION, 1, 0) != point_id(B, WS, VERSION, 1, 0)


def test_point_id_differs_across_workspaces():
    assert point_id(A, "ws_legal", VERSION, 1, 0) != point_id(A, "ws_finance", VERSION, 1, 0)


def test_point_id_is_stable_within_a_scope():
    assert point_id(A, WS, VERSION, 1, 0) == point_id(A, WS, VERSION, 1, 0)


@pytest.mark.parametrize("tenant, workspace", [("", WS), (A, "")])
def test_point_id_requires_tenant_and_workspace(tenant, workspace):
    with pytest.raises(ValueError):
        point_id(tenant, workspace, VERSION, 1, 0)


# ------------------------------------------------------------
# Ingestion
# ------------------------------------------------------------


def test_same_contract_ingested_by_two_tenants_keeps_both(both: QdrantRepository):
    # The regression: B's upsert used to replace A's points, leaving A with 0.
    assert both.count(_user(A)) == N
    assert both.count(_user(B)) == N
    assert both.count() == 2 * N


def test_reingest_by_same_tenant_updates_in_place(both: QdrantRepository):
    _ingest(both, A)
    assert both.count(_user(A)) == N
    assert both.count() == 2 * N


# ------------------------------------------------------------
# Search
# ------------------------------------------------------------


@pytest.mark.parametrize("hybrid", [False, True], ids=["dense", "dense+sparse_rrf"])
def test_search_returns_only_own_tenant(both: QdrantRepository, hybrid: bool):
    for tenant in (A, B):
        hits = both.search(
            ctx=_user(tenant),
            dense_vector=[1.0, 0.0, 0.0, 1.0],
            sparse_vector=Sparse(indices=[1, 10], values=[1.0, 0.5]) if hybrid else None,
            limit=10,
        )
        assert len(hits) == N
        assert {h["tenant_id"] for h in hits} == {tenant}


def test_unknown_tenant_sees_nothing(both: QdrantRepository):
    hits = both.search(ctx=_user("tenant_C"), dense_vector=[1.0, 0.0, 0.0, 1.0], limit=10)
    assert hits == []


def test_search_without_tenant_filter_raises(both: QdrantRepository):
    with pytest.raises(TenantFilterMissing):
        both._require_tenant_filter(None)


# ------------------------------------------------------------
# Version visibility
# ------------------------------------------------------------


def test_version_flip_is_scoped_to_its_tenant(both: QdrantRepository):
    both.set_version_current(B, VERSION, is_current=False)
    assert both.count(_user(B)) == 0      # B's version hidden
    assert both.count(_user(A)) == N      # A's identical version untouched


def test_version_flip_requires_a_tenant(both: QdrantRepository):
    with pytest.raises(TenantFilterMissing):
        both.set_version_current("", VERSION, is_current=False)


# ------------------------------------------------------------
# Two workers creating the collection at once
# ------------------------------------------------------------

def _racing_repo(client, monkeypatch):
    """A repository that, like a second worker, checked before the first created it."""
    repo = QdrantRepository(client=client, collection="race")
    monkeypatch.setattr(client, "collection_exists", lambda name: False)
    return repo


def test_a_collection_created_concurrently_is_used_not_an_error(monkeypatch):
    client = QdrantClient(":memory:")
    QdrantRepository(client=client, collection="race").ensure_collection(dimension=8)   # first worker
    _racing_repo(client, monkeypatch).ensure_collection(dimension=8)                     # used to fail the job


def test_a_concurrent_collection_of_the_wrong_width_is_still_refused(monkeypatch):
    client = QdrantClient(":memory:")
    QdrantRepository(client=client, collection="race").ensure_collection(dimension=8)
    with pytest.raises(ValueError, match="dimensions"):
        _racing_repo(client, monkeypatch).ensure_collection(dimension=16)
