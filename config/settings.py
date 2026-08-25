# -*- coding: utf-8 -*-
"""
config/settings.py

Environment-driven configuration. Replaces every hardcoded path and magic
number in V1.

Loading order (later wins):
    1. field defaults below
    2. .env file
    3. real environment variables

Usage:
    from config.settings import settings
    settings.tesseract_cmd
"""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# config/settings.py -> config/ -> project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings. Instantiate once via get_settings()."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # tolerate keys meant for other services
    )

    # ------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------
    environment: Literal["local", "dev", "staging", "prod"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "data" / "parsed_pdf_output"

    # ------------------------------------------------------------
    # Parsing — Phase 1.5
    # ------------------------------------------------------------
    tesseract_cmd: Optional[str] = None
    """Path to the tesseract binary. None => resolve from PATH."""

    ocr_min_chars: int = Field(default=100, ge=0)
    """Run OCR on a page only when selectable text is shorter than this.

    V1 OCRs every page unconditionally, which is roughly a 10x cost on
    digital-native PDFs. 100 chars is a reasonable floor: a page with
    less than that is almost certainly a scan or a figure.
    Set to 0 to force OCR on every page (useful for A/B measurement).
    """

    ocr_language: str = "eng"
    ocr_timeout_seconds: int = Field(default=90, gt=0)
    """Per-page OCR timeout. Prevents one malformed page hanging a worker."""

    render_scale: float = Field(default=2.0, gt=0)
    """Page render multiplier for OCR input. 2.0 ~= 144 DPI."""

    render_format: Literal["png", "webp"] = "webp"
    """WebP is 60-80% smaller than PNG at equivalent OCR fidelity."""

    min_image_pixels: int = Field(default=100, ge=0)
    """Drop extracted images narrower/shorter than this — rules and borders."""

    max_image_aspect_ratio: float = Field(default=10.0, gt=0)
    """Drop extreme aspect ratios — horizontal rules, decorative bars."""

    # ------------------------------------------------------------
    # Chunking — Phase 6
    # ------------------------------------------------------------
    chunk_size_tokens: int = Field(default=512, gt=0)
    chunk_overlap_ratio: float = Field(default=0.15, ge=0, lt=1)

    # ------------------------------------------------------------
    # Vector store — Phase 1.5+
    # ------------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None
    qdrant_collection: str = "chunks"

    # ------------------------------------------------------------
    # Models
    # ------------------------------------------------------------
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    generation_model: Optional[str] = None
    llm_api_key: Optional[str] = None

    # ------------------------------------------------------------
    # Retrieval — Phase 5
    # ------------------------------------------------------------
    dense_top_k: int = Field(default=100, gt=0)
    sparse_top_k: int = Field(default=100, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank_top_n: int = Field(default=50, gt=0)
    context_top_k: int = Field(default=6, gt=0)
    abstain_threshold: float = Field(default=0.35, ge=0, le=1)

    # ------------------------------------------------------------
    # Infrastructure — Phase 3+ (unset is fine until then)
    # ------------------------------------------------------------
    postgres_dsn: Optional[str] = None
    redis_url: Optional[str] = None
    s3_endpoint_url: Optional[str] = None
    s3_bucket: Optional[str] = None
    aws_region: str = "us-east-1"

    # ------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------
    @field_validator("tesseract_cmd")
    @classmethod
    def _validate_tesseract(cls, value: Optional[str]) -> Optional[str]:
        """Fail loudly at startup rather than at the first OCR call."""
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if not Path(value).exists():
            raise ValueError(
                f"TESSERACT_CMD points at a nonexistent path: {value}. "
                "Unset it to resolve tesseract from PATH."
            )
        return value

    # ------------------------------------------------------------
    # Derived
    # ------------------------------------------------------------
    @property
    def resolved_tesseract_cmd(self) -> Optional[str]:
        """Explicit path if set, otherwise whatever is on PATH."""
        return self.tesseract_cmd or shutil.which("tesseract")

    @property
    def chunk_overlap_tokens(self) -> int:
        return int(self.chunk_size_tokens * self.chunk_overlap_ratio)

    @property
    def is_local(self) -> bool:
        return self.environment == "local"

    def ensure_directories(self) -> None:
        """Create local working directories. No-op once storage moves to S3."""
        for directory in (self.data_dir, self.output_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor so .env is read once per process."""
    return Settings()


settings = get_settings()


if __name__ == "__main__":
    s = get_settings()
    print(f"environment          : {s.environment}")
    print(f"project_root         : {s.project_root}")
    print(f"output_dir           : {s.output_dir}")
    print(f"tesseract (config)   : {s.tesseract_cmd}")
    print(f"tesseract (resolved) : {s.resolved_tesseract_cmd}")
    print(f"ocr_min_chars        : {s.ocr_min_chars}")
    print(f"render_scale         : {s.render_scale}")
    print(f"render_format        : {s.render_format}")

    if s.resolved_tesseract_cmd is None:
        print("\nWARNING: tesseract not found. OCR will fail.")
    else:
        print("\nConfig OK.")