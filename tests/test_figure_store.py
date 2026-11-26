"""Figures go to object storage at ingest, and are read back from it.

The worker and the API do not share a disk in AWS, so a figure chunk must
point at an s3:// copy that both the model's context and the UI can load.
"""

import base64
from types import SimpleNamespace

import pytest

import src.repositories.object_store as object_store
from src.api.routers.chat import _figures
from src.core.context import single_tenant
from src.core.models import Chunk, ContentType
from src.ingestion.pipeline import IngestionPipeline
from src.repositories.object_store import ObjectStore, read_artifact

PNG = b"\x89PNG fake figure"


class FakeStore:
    bucket = "docs"
    artifact_key = staticmethod(ObjectStore.artifact_key)

    def __init__(self, fail=False):
        self.objects, self.fail = {}, fail

    def put_file_at(self, path, key, content_type):
        if self.fail:
            raise ConnectionError("s3 down")
        self.objects[key] = open(path, "rb").read()
        return f"s3://{self.bucket}/{key}"

    def get_bytes(self, key):
        return self.objects[key]


def _chunks(png_path):
    figure = Chunk(chunk_no=0, page_number=3, content_type=ContentType.IMAGE,
                   text="FIGURE: Kaplan-Meier", token_estimate=1, chunk_sha256="a",
                   metadata={"image_uri": str(png_path)})
    text = Chunk(chunk_no=1, page_number=3, content_type=ContentType.TEXT,
                 text="body", token_estimate=1, chunk_sha256="b")
    return [figure, text]


def _pipeline(store):
    pipe = IngestionPipeline.__new__(IngestionPipeline)   # no embedder or Qdrant needed
    pipe.figure_store = store
    return pipe


@pytest.fixture
def png(tmp_path):
    path = tmp_path / "figure_abc.png"
    path.write_bytes(PNG)
    return path


def test_figure_is_uploaded_and_chunk_points_at_s3(png, monkeypatch):
    store = FakeStore()
    chunks = _chunks(png)
    _pipeline(store)._publish_figures(chunks, single_tenant(document_id="keytruda", version_id="keytruda_v1"))

    uri = chunks[0].metadata["image_uri"]
    assert uri == "s3://docs/t_default/versions/keytruda_v1/figures/figure_abc.png"
    assert "image_uri" not in chunks[1].metadata

    # Read back the way the API does (context builder and chat response).
    monkeypatch.setattr(object_store, "_store", store)
    assert read_artifact(uri) == PNG
    citation = SimpleNamespace(marker=2, content_type="image", image_uri=uri)
    assert _figures([citation], include_images=True) == {2: base64.b64encode(PNG).decode()}
    assert _figures([citation], include_images=False) == {}


def test_failed_upload_keeps_the_local_path(png):
    chunks = _chunks(png)
    _pipeline(FakeStore(fail=True))._publish_figures(chunks, single_tenant(document_id="d", version_id="d_v1"))
    assert chunks[0].metadata["image_uri"] == str(png)


def test_artifact_outside_the_bucket_is_refused(monkeypatch):
    monkeypatch.setattr(object_store, "_store", FakeStore())
    with pytest.raises(ValueError):
        read_artifact("s3://someone-elses-bucket/key.png")
