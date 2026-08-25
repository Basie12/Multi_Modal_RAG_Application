# -*- coding: utf-8 -*-
"""
exception/custom_exception.py

Pipeline exception type. Wraps a lower-level error with the stage context
that produced it, so a failure reports where it happened as well as what
went wrong.
"""

from __future__ import annotations

from typing import Optional


class DocumentPortalException(Exception):
    """Raised when a pipeline stage fails.

    Preserves the original exception on `.error` and chains with `raise
    ... from exc` at the call site, so the full traceback survives.
    """

    def __init__(
        self,
        message: str,
        error: Optional[BaseException] = None,
        stage: Optional[str] = None,
        **context: object,
    ):
        self.message = message
        self.error = error
        self.stage = stage
        self.context = context

        parts = [message]
        if stage:
            parts.append(f"[stage={stage}]")
        if context:
            parts.append(" ".join(f"{k}={v}" for k, v in context.items()))
        if error:
            parts.append(f"caused by {type(error).__name__}: {error}")

        super().__init__(" | ".join(parts))

    def to_dict(self) -> dict:
        """Structured form for logging and API error responses."""
        return {
            "message": self.message,
            "stage": self.stage,
            "cause_type": type(self.error).__name__ if self.error else None,
            "cause": str(self.error) if self.error else None,
            **self.context,
        }