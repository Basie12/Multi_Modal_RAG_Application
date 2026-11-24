"""Citations only cover sources the model actually received.

ContextBuilder stops adding sources when its text budget (24,000 chars) runs
out; long hydrated tables trigger it in practice. Four ~7,000-char sources
reproduce that: three fit, the fourth is dropped. A marker pointing at the
dropped source must be reported as invalid, and the dropped source must not
be listed under the answer.

Retrieval and the LLM are fakes; ContextBuilder, citation building and
verification are the real code.
"""

import pytest

from src.generation import GenerationService
from src.generation.citations import build_citations
from src.generation.context_builder import BuiltContext, ContextBlock, ContextBuilder
from src.generation.service import sent_citations
from src.retrieval.service import RetrievalResult, RetrievedChunk
from src.core.context import system_context

N_SOURCES, CHARS = 4, 7_000


def _chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk_id=f"c{i}", document_id="contract", page_no=i,
                       content_type="text", text=f"SOURCE-{i} " + "x" * CHARS,
                       score=0.9, rerank_score=0.7)
        for i in range(1, N_SOURCES + 1)
    ]


class FakeRetrieval:
    def __init__(self):
        self.document_ids = "not called"

    def search(self, query, ctx, top_k=None, document_ids=None):
        self.document_ids = document_ids
        return RetrievalResult(query=query, chunks=_chunks(), reranked=True)


class FakeProvider:
    name = "fake"

    def __init__(self, reply: str = "", fail: bool = False):
        self.reply, self.fail, self.prompt = reply, fail, ""

    def complete(self, system, content, max_tokens=1500):
        self.prompt = "\n".join(b.get("text", "") for b in content)
        if self.fail:
            raise RuntimeError("provider down")
        return self.reply, 100, 20


def _answer(reply="", fail=False):
    provider = FakeProvider(reply, fail)
    service = GenerationService(retrieval=FakeRetrieval(), provider=provider,
                                context_builder=ContextBuilder())
    return service.answer("question?", system_context()), provider


def test_budget_drops_the_last_source_from_the_prompt():
    _, provider = _answer("Fact one [1].")
    assert "SOURCE-3" in provider.prompt
    assert "SOURCE-4" not in provider.prompt


def test_marker_for_a_dropped_source_is_invalid():
    # The gap: [4] used to count as valid although the model never saw source 4.
    answer, _ = _answer("Fact one [1]. Fact four [4].")
    assert answer.citation_report.hallucinated_markers == [4]
    assert [c.marker for c in answer.citations] == [1]


def test_a_refusal_is_an_abstention_and_lists_no_sources():
    # It used to list every source under "the sources do not say", as if they
    # supported an answer, and was scored as an answer, not an abstention.
    answer, _ = _answer("The provided sources do not mention this.")
    assert answer.abstained and answer.citations == []


def test_uncited_answer_still_lists_only_sources_the_model_received():
    answer, _ = _answer("Fact one without a citation, which needs one.")
    assert not answer.abstained
    assert [c.marker for c in answer.citations] == [1, 2, 3]


def test_dropped_source_is_not_listed_when_generation_fails():
    answer, _ = _answer(fail=True)
    assert answer.abstained
    assert [c.marker for c in answer.citations] == [1, 2, 3]


def test_drop_is_reported_as_degraded():
    answer, _ = _answer("Fact one [1].")
    assert any("dropped" in d and "[4]" in d for d in answer.degraded)


def test_nothing_reported_when_everything_fits():
    service = GenerationService(retrieval=FakeRetrieval(), provider=FakeProvider("Fact [4]."),
                                context_builder=ContextBuilder(max_text_chars=100_000))
    answer = service.answer("question?", system_context())
    assert answer.citation_report.hallucinated_markers == []
    assert not any("dropped" in d for d in answer.degraded)


def test_sent_citations_follow_markers_not_block_count():
    # Extra text blocks (e.g. "same page as source [1]" notes) and image blocks
    # must not make a dropped source look sent.
    citations = build_citations(_chunks())
    context = BuiltContext(
        blocks=[ContextBlock("text", text="[1] ...", marker=1),
                ContextBlock("image", marker=1),
                ContextBlock("text", text="(source [2] is on the same page as [1])", marker=2),
                ContextBlock("text", text="[3] ...", marker=3)],
        citations=citations, text_chars=0, images_included=1, images_skipped=0,
    )
    assert [c.marker for c in sent_citations(citations, context)] == [1, 2, 3]


@pytest.mark.parametrize("budget, expected", [(100_000, 4), (14_500, 2), (7_200, 1)])
def test_sent_count_tracks_the_budget(budget, expected):
    chunks = _chunks()
    citations = build_citations(chunks)
    context = ContextBuilder(max_text_chars=budget).build(chunks, citations)
    assert len(sent_citations(citations, context)) == expected


def test_a_label_filter_reaches_retrieval():
    # /v1/chat accepted document_ids but never passed them on.
    retrieval = FakeRetrieval()
    service = GenerationService(retrieval=retrieval, provider=FakeProvider("Fact [1]."),
                                context_builder=ContextBuilder())
    service.answer("question?", system_context(), document_ids=["eliquis"])
    assert retrieval.document_ids == ["eliquis"]
