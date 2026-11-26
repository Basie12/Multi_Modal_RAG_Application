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

import os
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
    data_dir: Path = PROJECT_ROOT / "data" / "fda" / "pdf"
    """The corpus: FDA prescribing information PDFs (DailyMed)."""
    output_dir: Path = Path(
        os.getenv("OUTPUT_DIR", str(PROJECT_ROOT / "data" / "parsed_pdf_output"))
    )
    """Debug artifacts from parsing. Overridden to writable scratch in
    containers, where /app is root-owned and the process is not."""

    # ------------------------------------------------------------
    # Parsing — Phase 1.5
    # ------------------------------------------------------------
    tesseract_cmd: Optional[str] = None
    """Path to the tesseract binary. None => resolve from PATH."""

    ocr_min_chars: int = Field(default=100, ge=0)
    """Run OCR on a page only when selectable text is shorter than this.

    V1 OCRs every page unconditionally, which is roughly a 10x cost on
    digital-native PDFs. 100 chars is a reasonable floor: a page with
    less than that is a scan, a blank page or a figure. A short layer that
    still has real words (a figure caption) is kept rather than replaced by
    OCR of the plot; see parsing.ocr.needs_ocr.
    Set to 0 to force OCR on every page (useful for A/B measurement).
    """

    ocr_scan_coverage: float = Field(default=0.85, ge=0)
    """A page whose largest image covers at least this share of the page
    area is treated as a scan. Scans are OCR'd even when they carry a text
    layer, because that layer usually comes from the scanner's own (often
    old, poor) OCR. Set above 1.0 to disable and trust every text layer.
    """

    ocr_quality_margin: float = Field(default=0.05, ge=0)
    """On a scanned page, Tesseract's text replaces the text layer unless it
    scores more than this much lower on `text_quality` (0..1)."""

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
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    """384-dim. Chosen over bge-large (1024-dim, 1.34GB) for deployment.

    CHANGING THIS REQUIRES A FULL RE-INDEX. Qdrant collections are
    created with a fixed vector dimension; existing points cannot be
    reinterpreted at a new size. Recreate the collection, then re-ingest.

    The size difference is what matters in a container: 130MB vs 1.34GB
    baked into every image, on every cold start. Whether the quality
    difference matters is an empirical question — run the golden set
    against both and compare.
    """

    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # --- Generation ---
    llm_provider: Optional[str] = None
    """bedrock | anthropic | openai. None = auto-detect.

    Auto-detect picks Bedrock when AWS credentials resolve and no API key
    is set, which is the state of a container running with an IAM task
    role.
    """

    generation_model: Optional[str] = None
    llm_api_key: Optional[str] = None
    """Not used with Bedrock. Leave unset in AWS — the task role supplies
    credentials through boto3's default chain."""

    bedrock_model_id: str = "global.anthropic.claude-sonnet-4-6"
    """Bedrock model or inference profile id.

    Newer Claude models are NOT reachable through their bare model id;
    Bedrock rejects those with an on-demand-throughput error. Use a
    cross-region inference profile, identified by its geography prefix:

        global.  dynamic routing, standard pricing
        us. / eu. / jp.   fixed geography, ~10% regional premium

    Confirm what your account and region actually expose:
        aws bedrock list-inference-profiles --region us-east-1
    """

    # ------------------------------------------------------------
    # Retrieval — Phase 5
    # ------------------------------------------------------------
    dense_top_k: int = Field(default=100, gt=0)
    sparse_top_k: int = Field(default=100, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank_top_n: int = Field(default=20, gt=0)
    """Hybrid candidates the cross-encoder reorders; its cost is linear in this.
    On the label golden set 20 keeps Hit@1 (0.667) and the calibrated threshold
    of 50, with Recall@5 0.933 vs 0.944, at 2.5x the speed: ~0.45 s per
    candidate on a CPU-only server (no GPU on the demo instance)."""
    context_top_k: int = Field(default=6, gt=0)
    figure_slot_window: int = Field(default=10, ge=0)
    """If no figure is among the context_top_k chunks but one ranks within this
    many, it replaces the last chunk so the model gets the image. 0 disables."""
    abstain_threshold: float = Field(default=0.62, ge=0, le=1)
    """Refuse without calling the LLM when the top rerank score is below this.

    Rerank scores are the cross-encoder's probability (0..1). Calibrated, not
    guessed: `python -m evaluation.runner calibrate --golden ...` measures the
    score of every golden question and suggests the highest value that never
    refuses an answerable question whose evidence was retrieved. On the FDA
    label corpus (bge-reranker-v2-m3, evaluation/golden_set.jsonl, 53
    questions, AUC 0.964) that is 0.62: it catches 4 of 8 unanswerable
    questions before the LLM (price, grapefruit, dabigatran, reversal agents)
    and refuses no answerable one (the lowest scores 0.69). The model declines
    most of the rest itself.
    Recalibrate when the corpus or reranker changes.
    """

    # ------------------------------------------------------------
    # Infrastructure — Phase 3+ (unset is fine until then)
    # ------------------------------------------------------------
    postgres_dsn: Optional[str] = None
    redis_url: Optional[str] = None
    s3_endpoint_url: Optional[str] = None
    s3_bucket: Optional[str] = None
    aws_region: str = "us-east-1"

    # ------------------------------------------------------------
    # Authentication — Amazon Cognito (OIDC)
    # ------------------------------------------------------------
    cognito_user_pool_id: Optional[str] = None
    """e.g. us-east-1_AbCdEf123. Unset outside ENVIRONMENT=local = every
    request is refused (fail closed)."""
    cognito_app_client_id: Optional[str] = None
    """The app client tokens must be issued for (`aud` on ID tokens,
    `client_id` on access tokens)."""
    cognito_region: Optional[str] = None
    """Defaults to AWS_REGION."""
    auth_tenant_claim: str = "custom:tenant_id"
    auth_workspaces_claim: str = "custom:workspaces"
    """Comma-separated workspace ids; absent = the default workspace."""
    auth_default_tenant: Optional[str] = None
    """Tenant for verified users whose token has no tenant claim (a
    single-tenant deployment). Unset = such tokens are refused."""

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