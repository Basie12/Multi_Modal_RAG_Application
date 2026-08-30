# -*- coding: utf-8 -*-
"""Request dependencies.

The rule this module exists to enforce: tenant_id is derived from the
verified token, never from a request body or client-settable header.
Phase 4 replaces the body of get_user_context with OIDC verification;
callers never change, because they already receive a UserContext and
have no way to influence what is in it.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import Depends, Header, HTTPException, status

from config.settings import settings
from src.core.context import DEFAULT_TENANT, DEFAULT_WORKSPACE, UserContext


async def get_user_context(
    authorization: Optional[str] = Header(default=None),
) -> UserContext:
    if settings.is_local and not authorization:
        return UserContext(
            tenant_id=DEFAULT_TENANT,
            user_id="dev",
            workspace_ids=[DEFAULT_WORKSPACE],
            roles=["admin"],
        )

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Phase 4: verify signature, issuer, audience, expiry; read claims.
    return UserContext(
        tenant_id=DEFAULT_TENANT,
        user_id="dev",
        workspace_ids=[DEFAULT_WORKSPACE],
        roles=["member"],
    )


def get_services() -> dict[str, Any]:
    from src.api.main import services

    if not services.get("ready"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=services.get("startup_error", "Services are still starting"),
        )
    return services


def get_generation(services: dict = Depends(get_services)):
    return services["generation"]


def get_retrieval(services: dict = Depends(get_services)):
    return services["retrieval"]


def get_jobs(services: dict = Depends(get_services)):
    return services["jobs"]
