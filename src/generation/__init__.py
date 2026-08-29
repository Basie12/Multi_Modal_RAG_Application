# -*- coding: utf-8 -*-
"""Generation: multimodal context assembly, LLM call, cited answers."""

from src.generation.citations import Citation, CitationReport, build_citations, verify
from src.generation.context_builder import ContextBuilder, SYSTEM_PROMPT
from src.generation.service import (
    Answer,
    AnthropicProvider,
    EchoProvider,
    GenerationService,
    OpenAIProvider,
    build_provider,
)

__all__ = [
    "GenerationService",
    "Answer",
    "ContextBuilder",
    "SYSTEM_PROMPT",
    "Citation",
    "CitationReport",
    "build_citations",
    "verify",
    "build_provider",
    "AnthropicProvider",
    "OpenAIProvider",
    "EchoProvider",
]
