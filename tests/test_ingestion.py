"""Ingestion dedupe: by file content, not file name.

The parser and embedder are replaced with fakes (the real ones need
Tesseract and a model download); the Qdrant repository is real, in memory.
The fake parser turns each line of a file into one chunk, so "editing a
contract" is changing a file's lines.
"""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

import src.ingestion.pipeline as pipeline_module
from src.core.context import IngestContext, UserContext, single_tenant
from src.core.models import Chunk, ContentType, ParseResult
from src.ingestion.pipeline import IngestionPipeline, JobState, file_sha256
from src.repositories.qdrant_repo import QdrantRepository

WS = "ws_default"


class FakeParser:
    calls = 0

    def __init__(self, pdf_path, **_):
        self.path = Path(pdf_path)

    def parse(self, save_output: bool = True) -> ParseResult:
        FakeParser.calls += 1
        lines = self.path.read_text().splitlines()
        chunks = [
            Chunk(chunk_no=i, page_number=1, content_type=ContentType.TEXT,
                  text=line, token_estimate=1, chunk_sha256=str(i))
            for i, line in enumerate(lines)
        ]
        return ParseResult(source_path=str(self.path), content_sha256="unused",
                           page_count=1, chunks=chunks)


class FakeEmbedder:
    name, dimension, supports_sparse, hit_rate = "fake", 4, False, 0.0

    def embed_chunks(self, chunks):
        return [[1.0, 0.0, 0.0, float(i)] for i in range(len(chunks))], [None] * len(chunks)


@pytest.fixture(autouse=True)
def fake_parser(monkeypatch):
    FakeParser.calls = 0
    monkeypatch.setattr(pipeline_module, "ComplexPDFParser", FakeParser)


@pytest.fixture
def repo() -> QdrantRepository:
    return QdrantRepository(client=QdrantClient(":memory:"), collection="ingest")


@pytest.fixture
def pipe(repo) -> IngestionPipeline:
    return IngestionPipeline(repository=repo, embedder=FakeEmbedder())


def _file(tmp_path: Path, name: str, *lines: str) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines))
    return path


def _texts(repo: QdrantRepository, tenant="t_default", workspace=WS) -> list[str]:
    hits = repo.search(ctx=UserContext(tenant_id=tenant, workspace_ids=[workspace]),
                       dense_vector=[1.0, 0.0, 0.0, 0.0], limit=50)
    return sorted(h["text"] for h in hits)


# ------------------------------------------------------------
# Identical content is skipped, before parsing
# ------------------------------------------------------------


def test_identical_reingest_is_deduplicated_without_parsing(tmp_path, pipe, repo):
    path = _file(tmp_path, "contract.pdf", "clause one", "clause two")
    assert pipe.ingest(path).state == JobState.READY
    assert FakeParser.calls == 1

    again = pipe.ingest(path)
    assert again.state == JobState.DEDUPLICATED
    assert FakeParser.calls == 1                      # no second parse
    assert _texts(repo) == ["clause one", "clause two"]


def test_same_bytes_under_a_new_name_is_deduplicated(tmp_path, pipe, repo):
    original = _file(tmp_path, "contract.pdf", "clause one", "clause two")
    copy = _file(tmp_path, "contract_copy.pdf", "clause one", "clause two")
    pipe.ingest(original)
    assert pipe.ingest(copy).state == JobState.DEDUPLICATED
    assert len(_texts(repo)) == 2                     # not indexed twice


def test_chunks_carry_the_file_hash(tmp_path, pipe, repo):
    path = _file(tmp_path, "contract.pdf", "clause one")
    pipe.ingest(path)
    hits = repo.search(ctx=UserContext(tenant_id="t_default", workspace_ids=[WS]),
                       dense_vector=[1.0, 0.0, 0.0, 0.0], limit=5)
    assert {h["content_sha256"] for h in hits} == {file_sha256(path)}


# ------------------------------------------------------------
# Changed content under the same name replaces the old version
# ------------------------------------------------------------


def test_changed_file_same_name_is_reindexed_and_replaces_old(tmp_path, pipe, repo):
    # The old bug: this was reported DEDUPLICATED and the amendment never indexed.
    path = _file(tmp_path, "contract.pdf", "old one", "old two", "old three")
    pipe.ingest(path)

    _file(tmp_path, "contract.pdf", "amended one", "amended two")
    result = pipe.ingest(path)
    assert result.state == JobState.READY
    assert _texts(repo) == ["amended one", "amended two"]   # old chunk #3 removed too


def test_changed_file_with_content_based_version_id_replaces_old(tmp_path, pipe, repo):
    # The API names versions "<stem>_<sha12>", so a new version gets new point ids.
    path = _file(tmp_path, "contract.pdf", "old one", "old two")
    pipe.ingest(path, ctx=single_tenant("contract", f"contract_{file_sha256(path)[:12]}"))

    _file(tmp_path, "contract.pdf", "amended one")
    pipe.ingest(path, ctx=single_tenant("contract", f"contract_{file_sha256(path)[:12]}"))
    assert _texts(repo) == ["amended one"]


def test_chunks_indexed_before_hashes_existed_are_replaced(tmp_path, pipe, repo):
    path = _file(tmp_path, "contract.pdf", "new one")
    legacy = IngestContext(tenant_id="t_default", workspace_id=WS,
                           document_id="contract", version_id="contract_v1")   # no hash
    pipe._ensure_collection()
    repo.upsert_chunks(chunks=FakeParser(_file(tmp_path, "old.txt", "legacy a", "legacy b")).parse().chunks,
                       dense_vectors=[[1.0, 0, 0, 0], [1.0, 0, 0, 1]], sparse_vectors=[None, None], ctx=legacy)

    assert pipe.ingest(path).state == JobState.READY       # no hash on file, so not "indexed"
    assert _texts(repo) == ["new one"]


# ------------------------------------------------------------
# Scope: dedupe and cleanup stay inside tenant and workspace
# ------------------------------------------------------------


def test_same_file_in_another_workspace_is_indexed_there(tmp_path, pipe, repo):
    path = _file(tmp_path, "contract.pdf", "clause one")
    pipe.ingest(path, ctx=single_tenant("contract", "contract_v1", workspace_id="ws_legal"))
    result = pipe.ingest(path, ctx=single_tenant("contract", "contract_v1", workspace_id="ws_finance"))
    assert result.state == JobState.READY
    assert _texts(repo, workspace="ws_legal") == ["clause one"]
    assert _texts(repo, workspace="ws_finance") == ["clause one"]


def test_changed_file_does_not_touch_other_workspace(tmp_path, pipe, repo):
    path = _file(tmp_path, "contract.pdf", "original")
    pipe.ingest(path, ctx=single_tenant("contract", "contract_v1", workspace_id="ws_legal"))
    pipe.ingest(path, ctx=single_tenant("contract", "contract_v1", workspace_id="ws_finance"))

    _file(tmp_path, "contract.pdf", "amended")
    pipe.ingest(path, ctx=single_tenant("contract", "contract_v1", workspace_id="ws_finance"))
    assert _texts(repo, workspace="ws_finance") == ["amended"]
    assert _texts(repo, workspace="ws_legal") == ["original"]


def test_same_file_for_another_tenant_is_indexed_for_it(tmp_path, pipe, repo):
    path = _file(tmp_path, "contract.pdf", "clause one")
    pipe.ingest(path, ctx=single_tenant("contract", "contract_v1", tenant_id="tenant_A"))
    result = pipe.ingest(path, ctx=single_tenant("contract", "contract_v1", tenant_id="tenant_B"))
    assert result.state == JobState.READY
    assert _texts(repo, tenant="tenant_A") == ["clause one"]
    assert _texts(repo, tenant="tenant_B") == ["clause one"]


def test_skip_if_indexed_false_reindexes_in_place(tmp_path, pipe, repo):
    path = _file(tmp_path, "contract.pdf", "clause one", "clause two")
    pipe.ingest(path)
    assert pipe.ingest(path, skip_if_indexed=False).state == JobState.READY
    assert FakeParser.calls == 2
    assert _texts(repo) == ["clause one", "clause two"]    # no duplicates
