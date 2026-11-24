"""Cross-encoder scores: one sigmoid, a true 0..1 probability.

The fake model behaves like sentence-transformers' CrossEncoder.predict: it
applies the model's own sigmoid unless the identity activation is passed. The
reranker used to add a second sigmoid on top, squashing every score into
~0.50-0.73 (an unrelated pair: 0.000016 -> 0.500004).

torch is not installed in CI (the reranker is an optional extra), so the
identity activation is replaced by a stand-in.
"""

import math

import pytest

import src.retrieval.service as service
from src.retrieval.service import CrossEncoderReranker, RetrievedChunk, sigmoid

LOGITS = {"relevant": 4.14, "unrelated": -11.0}
IDENTITY = object()


@pytest.fixture(autouse=True)
def no_torch(monkeypatch):
    monkeypatch.setattr(service, "_identity_activation", lambda: IDENTITY)


class FakeCrossEncoder:
    """predict() like sentence-transformers: sigmoid unless asked for logits."""

    def __init__(self, keyword="activation_fn"):
        self.keyword = keyword                          # "activation_fct" before v4

    def predict(self, pairs, **kwargs):
        activation = kwargs.pop(self.keyword, None)
        if kwargs:
            raise TypeError(f"unexpected keyword {list(kwargs)}")
        logits = [LOGITS[text] for _, text in pairs]
        return logits if activation is IDENTITY else [sigmoid(x) for x in logits]


def _reranker(model):
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)   # skip the model download
    reranker.name, reranker._model = "fake", model
    return reranker


def _chunks():
    return [RetrievedChunk(chunk_id=t, document_id="d", page_no=1, content_type="text", text=t, score=0.5)
            for t in ("unrelated", "relevant")]


@pytest.mark.parametrize("keyword", ["activation_fn", "activation_fct"])   # sentence-transformers 4+ / 3.x
def test_scores_are_one_sigmoid_of_the_logit(keyword):
    ranked = _reranker(FakeCrossEncoder(keyword)).rerank("q", _chunks())
    assert [c.text for c in ranked] == ["relevant", "unrelated"]
    assert ranked[0].rerank_score == pytest.approx(sigmoid(4.14))          # ~0.984
    assert ranked[1].rerank_score == pytest.approx(sigmoid(-11.0))         # ~0.000017, not 0.5


def test_unrelated_pairs_are_no_longer_floored_at_one_half():
    ranked = _reranker(FakeCrossEncoder()).rerank("q", _chunks())
    double = 1 / (1 + math.exp(-sigmoid(-11.0)))                           # the old behaviour
    assert double == pytest.approx(0.5, abs=1e-4)
    assert ranked[1].rerank_score < 0.001


@pytest.mark.parametrize("x", [-1000.0, -50.0, 0.0, 50.0, 1000.0])
def test_sigmoid_is_overflow_safe(x):
    y = sigmoid(x)
    assert 0.0 <= y <= 1.0
    if x == 0:
        assert y == 0.5


def test_a_named_label_section_moves_up_but_a_disease_heading_does_not():
    from src.retrieval.service import with_section_match

    def chunk(cid, score, title):
        c = RetrievedChunk(chunk_id=cid, document_id="d", page_no=1, content_type="text",
                           text=cid, score=0.5, metadata={"section_title": title})
        c.rerank_score = score
        return c

    ranked = [chunk("adverse", 0.97, "adverse reactions"), chunk("contra", 0.81, "contraindications")]
    assert [c.chunk_id for c in with_section_match("What are the contraindications to KEYTRUDA?", ranked)] \
        == ["contra", "adverse"]
    assert ranked[1].rerank_score == 0.81                        # ordering only
    dosing = [chunk("dose", 0.95, "dosage and administration"), chunk("trial", 0.80, "melanoma")]
    assert [c.chunk_id for c in with_section_match("KEYTRUDA dose for melanoma?", dosing)] == ["dose", "trial"]
