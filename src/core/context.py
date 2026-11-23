# -*- coding: utf-8 -*-
"""
src/core/context.py

Identity and scope for a single request or ingestion job.

The one rule this file exists to enforce: tenant_id is derived from a
verified token and passed explicitly. No component reads it from a
request body, a query string, or a client-settable header, because in a
RAG system that mistake does not raise — it returns a fluent answer built
from another tenant's documents.

Until auth lands in Phase 4, construct these with system_context() or
single_tenant(). The shape is right from the start so nothing needs
re-indexing later.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class UserContext(BaseModel):
    """Who is asking, and what they are allowed to see."""

    tenant_id: str = Field(min_length=1)
    user_id: Optional[str] = None
    workspace_ids: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    as_of: Optional[int] = None  # epoch seconds; None = now

    model_config = {"frozen": True}  # immutable once built

    @property
    def principals(self) -> list[str]:
        """Identifiers matched against a chunk's acl_principals.

        A user sees a document if it grants access to them directly, to
        one of their roles, or to a workspace they belong to.
        """
        out: list[str] = []
        if self.user_id:
            out.append(f"user_{self.user_id}")
        out.extend(f"role_{r}" for r in self.roles)
        out.extend(f"ws_{w}" for w in self.workspace_ids)
        return out

    def is_scoped_to(self, workspace_id: str) -> bool:
        return workspace_id in self.workspace_ids


class IngestContext(BaseModel):
    """Ownership metadata stamped onto every chunk at ingestion.

    These fields land in the Qdrant payload. They exist before
    multi-tenancy is enforced because adding them later means a full
    re-index of every document.
    """

    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    uploaded_by: Optional[str] = None
    acl_principals: list[str] = Field(default_factory=list)
    doc_type: Optional[str] = None
    counterparty: Optional[str] = None
    effective_from: Optional[int] = None
    effective_to: Optional[int] = None
    content_sha256: Optional[str] = None
    """SHA-256 of the source file. Set by the ingestion pipeline; the
    dedupe check and stale-version cleanup key on it."""

    def payload_fields(self) -> dict:
        """The tenancy portion of a Qdrant point payload."""
        return {
            "tenant_id": self.tenant_id,
            "workspace_id": self.workspace_id,
            "document_id": self.document_id,
            "version_id": self.version_id,
            "is_current": True,
            "acl_principals": self.acl_principals or [f"ws_{self.workspace_id}"],
            "doc_type": self.doc_type,
            "counterparty": self.counterparty,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "content_sha256": self.content_sha256,
        }


# ------------------------------------------------------------
# Pre-auth helpers
# ------------------------------------------------------------

DEFAULT_TENANT = "t_default"
DEFAULT_WORKSPACE = "ws_default"


def single_tenant(
    document_id: str,
    version_id: str,
    tenant_id: str = DEFAULT_TENANT,
    workspace_id: str = DEFAULT_WORKSPACE,
    **kwargs,
) -> IngestContext:
    """Ingest context for the pre-Phase-4 single-tenant deployment."""
    return IngestContext(
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        document_id=document_id,
        version_id=version_id,
        **kwargs,
    )


def system_context(
    tenant_id: str = DEFAULT_TENANT,
    workspace_id: str = DEFAULT_WORKSPACE,
) -> UserContext:
    """Query context for local development and tests."""
    return UserContext(
        tenant_id=tenant_id,
        user_id="system",
        workspace_ids=[workspace_id],
        roles=["admin"],
    )
