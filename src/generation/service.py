# -*- coding: utf-8 -*-
"""
src/generation/service.py

Retrieval -> multimodal context -> LLM -> cited answer.

The provider is pluggable for the same reasons the embedder is: the model
is a versioned config value that eval runs record, and CI needs to
exercise the path without an API key or a network call.

Abstention is honoured here rather than overridden. When retrieval
declines to answer, generation returns that decision as the answer. The
common failure mode in RAG systems is a generator that produces something
plausible from weak evidence, which is exactly what the threshold exists
to prevent.
"""

from __future__ import annotations

import time
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.core.context import UserContext
from src.generation.citations import (
    Citation,
    CitationReport,
    build_citations,
    render_sources,
    verify,
)
from src.generation.context_builder import (
    SYSTEM_PROMPT,
    ContextBuilder,
    build_user_message,
)
from src.retrieval.service import RetrievalResult, RetrievalService

logger = CustomLogger().get_logger(__name__)


class Answer(BaseModel):
    """A generated answer and everything needed to audit it."""

    question: str
    text: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    abstain_reason: Optional[str] = None
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    images_included: int = 0
    citation_report: Optional[CitationReport] = None
    degraded: list[str] = Field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.generation_ms

    @property
    def is_grounded(self) -> bool:
        return bool(self.citation_report and self.citation_report.is_grounded)

    def rendered(self) -> str:
        return self.text + render_sources(self.citations)

    def summary(self) -> str:
        if self.abstained:
            return f"[abstained] {self.abstain_reason}"
        grounding = (
            self.citation_report.summary() if self.citation_report else "unverified"
        )
        return (
            f"{len(self.citations)} cited · {grounding} · "
            f"{self.total_ms:.0f}ms ({self.retrieval_ms:.0f} retrieval)"
        )


# ------------------------------------------------------------
# Providers
# ------------------------------------------------------------


class LLMProvider(Protocol):
    name: str

    def complete(
        self, system: str, content: list[dict[str, Any]], max_tokens: int
    ) -> tuple[str, int, int]: ...


class AnthropicProvider:
    """Claude, via the Messages API. Handles image blocks natively."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        import anthropic

        self.name = model or settings.generation_model or "claude-sonnet-4-6"
        self._client = anthropic.Anthropic(api_key=api_key or settings.llm_api_key)

    def complete(
        self, system: str, content: list[dict[str, Any]], max_tokens: int = 1500
    ) -> tuple[str, int, int]:
        kwargs = {
            "model": self.name,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
        }
        try:
            # Near-deterministic: this is extraction, not prose.
            response = self._client.messages.create(temperature=0.1, **kwargs)
        except TypeError:
            # Some SDK/model combinations do not accept temperature.
            # Sampling defaults are acceptable; failing the query is not.
            response = self._client.messages.create(**kwargs)
        text = "\n".join(b.text for b in response.content if b.type == "text")
        return text, response.usage.input_tokens, response.usage.output_tokens


class OpenAIProvider:
    """OpenAI chat completions with image_url blocks."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        from openai import OpenAI

        self.name = model or settings.generation_model or "gpt-4o"
        self._client = OpenAI(api_key=api_key or settings.llm_api_key)

    def complete(
        self, system: str, content: list[dict[str, Any]], max_tokens: int = 1500
    ) -> tuple[str, int, int]:
        converted: list[dict[str, Any]] = []
        for block in content:
            if block["type"] == "text":
                converted.append(block)
            else:
                src = block["source"]
                converted.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{src['media_type']};base64,{src['data']}"
                        },
                    }
                )

        response = self._client.chat.completions.create(
            model=self.name,
            max_tokens=max_tokens,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": converted},
            ],
        )
        usage = response.usage
        return (
            response.choices[0].message.content or "",
            usage.prompt_tokens,
            usage.completion_tokens,
        )


class EchoProvider:
    """Offline provider that extracts from context without a model.

    Produces a correctly-cited answer assembled from the top source, so
    the full pipeline — retrieval, context assembly, citation parsing,
    grounding verification — can be tested with no API key. It does not
    reason; it is not a substitute for a model.
    """

    name = "echo-stub"

    def complete(
        self, system: str, content: list[dict[str, Any]], max_tokens: int = 1500
    ) -> tuple[str, int, int]:
        sources = [
            b["text"]
            for b in content
            if b["type"] == "text" and b["text"].startswith("[")
        ]
        if not sources:
            return "The provided sources do not contain an answer.", 0, 0

        first = sources[0]
        marker = first[: first.index("]") + 1] if "]" in first else "[1]"
        body = first.split("\n", 1)[1] if "\n" in first else first
        excerpt = " ".join(body.split())[:300]

        text = f"Based on the retrieved sources: {excerpt} {marker}"
        return text, sum(len(str(b)) for b in content) // 4, len(text) // 4


def build_provider(offline: bool = False) -> LLMProvider:
    """Pick a provider from config, falling back to the offline stub."""
    if offline:
        return EchoProvider()

    model = (settings.generation_model or "").lower()
    try:
        if "claude" in model:
            return AnthropicProvider()
        if "gpt" in model or "o1" in model or "o3" in model:
            return OpenAIProvider()
        if settings.llm_api_key:
            return AnthropicProvider()
    except Exception as exc:
        logger.warning("llm_provider_unavailable", model=model, error=str(exc))

    logger.warning(
        "using_echo_provider",
        note="set GENERATION_MODEL and LLM_API_KEY for real generation",
    )
    return EchoProvider()


# ------------------------------------------------------------
# Service
# ------------------------------------------------------------


class GenerationService:
    """Answers questions over the indexed corpus, with citations."""

    def __init__(
        self,
        retrieval: Optional[RetrievalService] = None,
        provider: Optional[LLMProvider] = None,
        context_builder: Optional[ContextBuilder] = None,
        offline: bool = False,
    ):
        self.retrieval = retrieval or RetrievalService(offline=offline)
        self.provider = provider or build_provider(offline=offline)
        self.context_builder = context_builder or ContextBuilder()

    def answer(
        self,
        question: str,
        ctx: UserContext,
        top_k: Optional[int] = None,
        include_images: bool = True,
        max_tokens: int = 1500,
    ) -> Answer:
        """Retrieve, assemble context, generate, and verify grounding."""
        retrieval = self.retrieval.search(question, ctx, top_k=top_k)

        # Abstention from retrieval is the answer, not a suggestion.
        if retrieval.abstained:
            logger.info("generation_abstained", reason=retrieval.abstain_reason)
            return Answer(
                question=question,
                text=(
                    "I don't find enough supporting evidence in the indexed "
                    "documents to answer that reliably."
                ),
                abstained=True,
                abstain_reason=retrieval.abstain_reason,
                model=self.provider.name,
                retrieval_ms=retrieval.latency_ms,
            )

        degraded: list[str] = []
        if not retrieval.reranked:
            degraded.append("results not reranked")

        citations = build_citations(retrieval.chunks)
        self.context_builder.include_images = include_images
        context = self.context_builder.build(retrieval.chunks, citations)

        if context.images_skipped:
            degraded.append(f"{context.images_skipped} image(s) unavailable")

        started = time.perf_counter()
        try:
            text, prompt_tokens, completion_tokens = self.provider.complete(
                system=SYSTEM_PROMPT,
                content=build_user_message(question, context),
                max_tokens=max_tokens,
            )
        except Exception as exc:
            logger.exception("generation_failed", error=str(exc))
            return Answer(
                question=question,
                text="Generation failed. The retrieved sources are listed below.",
                citations=citations,
                abstained=True,
                abstain_reason=f"generation error: {exc}",
                model=self.provider.name,
                retrieval_ms=retrieval.latency_ms,
                degraded=degraded + ["generation failed"],
            )

        generation_ms = (time.perf_counter() - started) * 1000

        # Did the model actually cite what it was given?
        report = verify(text, citations)
        if report.hallucinated_markers:
            logger.warning(
                "citation_markers_invalid", markers=report.hallucinated_markers
            )

        answer = Answer(
            question=question,
            text=text,
            citations=report.citations or citations,
            model=self.provider.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            retrieval_ms=retrieval.latency_ms,
            generation_ms=generation_ms,
            images_included=context.images_included,
            citation_report=report,
            degraded=degraded,
        )

        logger.info(
            "generation_completed",
            model=self.provider.name,
            cited=len(answer.citations),
            coverage=round(report.coverage, 3),
            grounded=report.is_grounded,
            images=context.images_included,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_ms=round(answer.total_ms, 1),
        )
        return answer
