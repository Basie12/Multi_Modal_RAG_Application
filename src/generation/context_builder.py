# -*- coding: utf-8 -*-
"""
src/generation/context_builder.py

Assembles retrieved evidence into a multimodal prompt payload.

This is where "retrieve on text, generate on pixels" is implemented. A
chunk of content_type=image was retrieved via its caption and OCR text,
but the model should see the actual image — a signature block or a
network diagram carries information no caption preserves.

Tables are hydrated the same way: retrieval matches a compact summary,
generation receives the full table.
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Optional

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.generation.citations import Citation
from src.retrieval.service import RetrievedChunk

logger = CustomLogger().get_logger(__name__)

# Guardrail: image payloads dominate token cost and latency.
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024


class ContextBlock:
    """One block of prompt content: text, or an image."""

    __slots__ = ("kind", "text", "media_type", "data", "marker")

    def __init__(
        self,
        kind: str,
        text: str = "",
        media_type: str = "",
        data: str = "",
        marker: Optional[int] = None,
    ):
        self.kind = kind
        self.text = text
        self.media_type = media_type
        self.data = data
        self.marker = marker


class BuiltContext:
    """Assembled prompt content plus the accounting for it."""

    def __init__(
        self,
        blocks: list[ContextBlock],
        citations: list[Citation],
        text_chars: int,
        images_included: int,
        images_skipped: int,
    ):
        self.blocks = blocks
        self.citations = citations
        self.text_chars = text_chars
        self.images_included = images_included
        self.images_skipped = images_skipped

    @property
    def estimated_tokens(self) -> int:
        # ~1500 tokens is a reasonable per-image estimate for current
        # vision models; text at ~4 chars/token.
        return self.text_chars // 4 + self.images_included * 1500

    def summary(self) -> str:
        return (
            f"{len(self.citations)} sources, {self.images_included} image(s), "
            f"~{self.estimated_tokens} tokens"
        )


class ContextBuilder:
    """Turns retrieved chunks into a model-ready payload."""

    def __init__(
        self,
        max_images: int = MAX_IMAGES,
        include_images: bool = True,
        max_text_chars: int = 24_000,
    ):
        self.max_images = max_images
        self.include_images = include_images
        self.max_text_chars = max_text_chars

    def build(
        self, chunks: list[RetrievedChunk], citations: list[Citation]
    ) -> BuiltContext:
        blocks: list[ContextBlock] = []
        text_chars = 0
        images_included = 0
        images_skipped = 0

        for citation, chunk in zip(citations, chunks):
            body = self._render_text(citation.marker, chunk)

            if text_chars + len(body) > self.max_text_chars:
                logger.warning(
                    "context_text_budget_reached",
                    marker=citation.marker,
                    chars=text_chars,
                )
                break

            blocks.append(ContextBlock("text", text=body, marker=citation.marker))
            text_chars += len(body)

            # The image itself, not just its caption.
            if (
                self.include_images
                and chunk.content_type == "image"
                and chunk.image_uri
                and images_included < self.max_images
            ):
                block = self._load_image(chunk.image_uri, citation.marker)
                if block:
                    blocks.append(block)
                    images_included += 1
                else:
                    images_skipped += 1

        return BuiltContext(
            blocks=blocks,
            citations=citations[: len([b for b in blocks if b.kind == "text"])],
            text_chars=text_chars,
            images_included=images_included,
            images_skipped=images_skipped,
        )

    # ------------------------------------------------------------

    def _render_text(self, marker: int, chunk: RetrievedChunk) -> str:
        """Format one piece of evidence with its citation marker."""
        header = f"[{marker}] {chunk.source_label}"

        if chunk.content_type in ("table_summary", "table_rows"):
            body = self._hydrate_table(chunk)
        else:
            body = chunk.text

        return f"{header}\n{body}\n"

    def _hydrate_table(self, chunk: RetrievedChunk) -> str:
        """Load the full table when retrieval matched only its summary."""
        if not chunk.table_uri:
            return chunk.text

        try:
            path = Path(chunk.table_uri)
            if path.exists() and path.stat().st_size < 200_000:
                return f"{chunk.text}\n\nFULL TABLE:\n{path.read_text('utf-8')}"
        except Exception as exc:
            logger.warning(
                "table_hydration_failed", table_uri=chunk.table_uri, error=str(exc)
            )

        return chunk.text

    @staticmethod
    def _load_image(uri: str, marker: int) -> Optional[ContextBlock]:
        """Read image bytes as base64 for the model message."""
        try:
            path = Path(uri)
            if not path.exists():
                logger.warning("image_missing", image_uri=uri)
                return None

            size = path.stat().st_size
            if size > MAX_IMAGE_BYTES:
                logger.warning("image_too_large", image_uri=uri, bytes=size)
                return None

            media_type = mimetypes.guess_type(uri)[0] or "image/png"
            return ContextBlock(
                "image",
                media_type=media_type,
                data=base64.b64encode(path.read_bytes()).decode("ascii"),
                marker=marker,
            )
        except Exception as exc:
            logger.warning("image_load_failed", image_uri=uri, error=str(exc))
            return None


# ------------------------------------------------------------
# Prompt
# ------------------------------------------------------------

SYSTEM_PROMPT = """You answer questions about contracts, policies, and incident records using only the provided sources.

Rules:
1. Use ONLY information in the numbered sources. Never use outside knowledge about what a contract typically says.
2. Cite every factual claim with its source marker, e.g. [1] or [2, 3].
3. If the sources do not contain the answer, say so plainly. Do not infer or fill gaps.
4. Quote exact figures, dates, notice periods, and section references as written.
5. When a defined term appears (a capitalized term like "Confidential Information"), use the contract's own definition if it is present in the sources, not the ordinary meaning.
6. When sources conflict, say so and cite both rather than choosing silently.
7. Be concise. A short accurate answer beats a long hedged one.

An unsupported answer is worse than no answer. These documents carry legal and financial consequences."""


def build_user_message(question: str, context: BuiltContext) -> list[dict[str, Any]]:
    """Provider-neutral message content: text and image blocks."""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": "SOURCES\n" + "=" * 40}
    ]

    for block in context.blocks:
        if block.kind == "text":
            content.append({"type": "text", "text": block.text})
        else:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": block.media_type,
                        "data": block.data,
                    },
                }
            )
            content.append(
                {"type": "text", "text": f"(image above belongs to source [{block.marker}])"}
            )

    content.append(
        {"type": "text", "text": f"\n{'=' * 40}\nQUESTION: {question}"}
    )
    return content
