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
        response = self._client.messages.create(
            model=self.name,
            max_tokens=max_tokens,
            temperature=0.1,  # near-deterministic: this is extraction, not prose
            system=system,
            messages=[{"role": "user", "content": content}],
        )
        text = "\n".join(b.text for b in response.content if b.type == "text")
        return text, response.usage.input_tokens, response.usage.output_tokens


class BedrockProvider:
    """Claude via Amazon Bedrock, using the Converse API.

    Two reasons to prefer this over the direct Anthropic API in AWS:

      - Credentials come from the IAM task role via boto3's default chain.
        No API key is stored, rotated, or leaked into a container layer.
      - Traffic stays inside AWS. With a VPC endpoint it never touches the
        public internet, which is the difference between "we call an
        external LLM vendor" and "we call an AWS service" in a security
        review.

    Converse gives one message shape across model families, so switching
    models is a config change rather than a code change.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
    ):
        import boto3
        from botocore.config import Config

        self.name = model_id or settings.generation_model or settings.bedrock_model_id
        self.region = region or settings.aws_region

        self._client = boto3.client(
            "bedrock-runtime",
            region_name=self.region,
            config=Config(
                retries={"max_attempts": 3, "mode": "adaptive"},
                read_timeout=120,
                connect_timeout=10,
            ),
        )
        logger.info("bedrock_provider_ready", model=self.name, region=self.region)

    # ------------------------------------------------------------

    @staticmethod
    def _to_converse_content(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Translate provider-neutral blocks into Converse format.

        Converse takes RAW IMAGE BYTES, not base64 — unlike the Anthropic
        Messages API. The context builder emits base64, so decode here
        rather than pushing the difference upstream.
        """
        import base64

        out: list[dict[str, Any]] = []
        for block in content:
            if block["type"] == "text":
                out.append({"text": block["text"]})
                continue

            source = block["source"]
            media_type = source.get("media_type", "image/png")
            image_format = media_type.split("/")[-1].lower()
            if image_format == "jpg":
                image_format = "jpeg"

            out.append(
                {
                    "image": {
                        "format": image_format,
                        "source": {"bytes": base64.b64decode(source["data"])},
                    }
                }
            )
        return out

    def complete(
        self, system: str, content: list[dict[str, Any]], max_tokens: int = 1500
    ) -> tuple[str, int, int]:
        from botocore.exceptions import ClientError

        try:
            response = self._client.converse(
                modelId=self.name,
                system=[{"text": system}],
                messages=[
                    {"role": "user", "content": self._to_converse_content(content)}
                ],
                inferenceConfig={
                    "maxTokens": max_tokens,
                    # Near-deterministic: this is extraction, not prose.
                    "temperature": 0.1,
                },
            )

        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            message = str(exc)

            # The most common Bedrock setup failure, with an unhelpful
            # default message. Newer Claude models are only reachable
            # through a cross-region inference profile; the bare model ID
            # is rejected.
            if "on-demand throughput isn" in message or "inference profile" in message:
                raise RuntimeError(
                    f"Bedrock rejected model id '{self.name}'. Newer Claude models "
                    f"require a cross-region inference profile, not the base model "
                    f"id — prefix it with your geography, e.g. "
                    f"'us.{self.name}' or 'global.{self.name}'. "
                    f"List valid ids with: aws bedrock list-inference-profiles "
                    f"--region {self.region}"
                ) from exc

            if code == "AccessDeniedException":
                raise RuntimeError(
                    f"Bedrock access denied for '{self.name}' in {self.region}. "
                    f"Check that (1) model access is enabled in the Bedrock console, "
                    f"and (2) the task role allows bedrock:InvokeModel on this model."
                ) from exc

            raise

        text = "\n".join(
            block["text"]
            for block in response["output"]["message"]["content"]
            if "text" in block
        )
        usage = response.get("usage", {})
        return text, usage.get("inputTokens", 0), usage.get("outputTokens", 0)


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
    """Pick a provider from config, falling back to the offline stub.

    Bedrock is preferred when LLM_PROVIDER=bedrock or when no API key is
    present but AWS credentials are — which is exactly the state of a
    container running with an IAM task role.
    """
    if offline:
        return EchoProvider()

    provider = (settings.llm_provider or "").lower()
    model = (settings.generation_model or "").lower()

    try:
        if provider == "bedrock":
            return BedrockProvider()
        if provider == "anthropic":
            return AnthropicProvider()
        if provider == "openai":
            return OpenAIProvider()

        # Auto-detect. An IAM role and no API key means Bedrock.
        if not settings.llm_api_key and _has_aws_credentials():
            logger.info("provider_autodetected", provider="bedrock")
            return BedrockProvider()
        if "claude" in model:
            return AnthropicProvider()
        if "gpt" in model or "o1" in model or "o3" in model:
            return OpenAIProvider()
        if settings.llm_api_key:
            return AnthropicProvider()

    except Exception as exc:
        logger.warning("llm_provider_unavailable", provider=provider, error=str(exc))

    logger.warning(
        "using_echo_provider",
        note="set LLM_PROVIDER=bedrock with an IAM role, or GENERATION_MODEL + LLM_API_KEY",
    )
    return EchoProvider()


def _has_aws_credentials() -> bool:
    """Whether boto3 can resolve credentials from any source in its chain.

    Covers the ECS task role, EC2 instance profile, SSO, and a local
    profile — without caring which, which is the point of using the
    default chain rather than passing keys.
    """
    try:
        import boto3

        return boto3.Session().get_credentials() is not None
    except Exception:
        return False


# ------------------------------------------------------------
# Service
# ------------------------------------------------------------


def sent_citations(citations: list[Citation], context) -> list[Citation]:
    """The citations whose source text actually went into the prompt.

    Derived from the markers on the built text blocks rather than from a
    count, so extra text blocks (notes, image captions) cannot shift it.
    """
    sent = {b.marker for b in context.blocks if b.kind == "text" and b.marker is not None}
    return [c for c in citations if c.marker in sent]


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
        document_ids: Optional[list[str]] = None,
    ) -> Answer:
        """Retrieve, assemble context, generate, and verify grounding.

        `document_ids` restricts retrieval to those labels (inside the
        caller's tenant filter, never instead of it)."""
        retrieval = self.retrieval.search(question, ctx, top_k=top_k, document_ids=document_ids)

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

        retrieved = build_citations(retrieval.chunks)
        self.context_builder.include_images = include_images
        context = self.context_builder.build(retrieval.chunks, retrieved)

        # Only sources the model actually received are citable. The builder
        # stops adding sources when the text budget runs out (hydrated tables
        # are long), so the last ones can be dropped; a marker pointing at a
        # dropped source must count as invalid, and the source must not be
        # listed under the answer.
        citations = sent_citations(retrieved, context)
        sent_markers = {c.marker for c in citations}
        dropped = [c.marker for c in retrieved if c.marker not in sent_markers]
        if dropped:
            logger.warning("sources_dropped_from_context", markers=dropped)
            degraded.append(
                f"{len(dropped)} source(s) dropped to fit the context budget: "
                + ", ".join(f"[{m}]" for m in dropped)
            )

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

        # A refusal ("the label does not mention X") cites nothing and claims
        # nothing: it is an abstention, and no source is listed under it as
        # if it supported an answer.
        refused = report.is_refusal and bool(text.strip())
        answer = Answer(
            question=question,
            text=text,
            citations=[] if refused else (report.citations or citations),
            abstained=refused,
            abstain_reason="the model found no answer in the sources" if refused else None,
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