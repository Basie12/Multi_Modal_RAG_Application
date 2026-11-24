# -*- coding: utf-8 -*-
"""Request dependencies.

The rule this module exists to enforce: tenant_id is derived from the
verified token, never from a request body or client-settable header.

Tokens are Amazon Cognito JWTs (ID or access tokens). A token is accepted
only if its RS256 signature verifies against the user pool's published
keys, it was issued by that pool, it has not expired, and it was issued
for this application. Outside ENVIRONMENT=local, a deployment without a
configured user pool refuses every request: it never falls back to
"any token is fine".
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import jwt
from fastapi import Depends, Header, HTTPException, status

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.core.context import DEFAULT_TENANT, DEFAULT_WORKSPACE, UserContext

logger = CustomLogger().get_logger(__name__)

LEEWAY_SECONDS = 30   # clock skew between Cognito and this host


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _dev_context() -> UserContext:
    return UserContext(
        tenant_id=DEFAULT_TENANT,
        user_id="dev",
        workspace_ids=[DEFAULT_WORKSPACE],
        roles=["admin"],
    )


def cognito_issuer() -> Optional[str]:
    if not (settings.cognito_user_pool_id and settings.cognito_app_client_id):
        return None
    region = settings.cognito_region or settings.aws_region
    return f"https://cognito-idp.{region}.amazonaws.com/{settings.cognito_user_pool_id}"


@lru_cache(maxsize=4)
def _jwks_client(jwks_url: str) -> jwt.PyJWKClient:
    # Keys are fetched once and cached; an unknown kid triggers a refetch,
    # so Cognito key rotation needs no restart.
    return jwt.PyJWKClient(jwks_url, cache_keys=True, lifespan=3600)


def _signing_key(token: str, issuer: str):
    return _jwks_client(f"{issuer}/.well-known/jwks.json").get_signing_key_from_jwt(token).key


def verify_token(token: str) -> dict[str, Any]:
    """Claims of a valid Cognito token for this app, or HTTP 401."""
    issuer = cognito_issuer()
    if issuer is None:
        raise _unauthorized("Authentication is not configured")
    try:
        claims = jwt.decode(
            token,
            _signing_key(token, issuer),
            algorithms=["RS256"],
            issuer=issuer,
            leeway=LEEWAY_SECONDS,
            options={"require": ["exp", "iat", "iss", "token_use"], "verify_aud": False},
        )
    except (jwt.PyJWTError, jwt.PyJWKClientError) as exc:
        logger.info("auth_token_rejected", reason=type(exc).__name__)
        raise _unauthorized("Invalid or expired token")

    # Cognito ID tokens name the app client in `aud`, access tokens in `client_id`.
    client = settings.cognito_app_client_id
    use = claims.get("token_use")
    if not ((use == "id" and claims.get("aud") == client)
            or (use == "access" and claims.get("client_id") == client)):
        logger.info("auth_token_rejected", reason="wrong_client_or_token_use", token_use=use)
        raise _unauthorized("Token was not issued for this application")
    return claims


def context_from_claims(claims: dict[str, Any]) -> UserContext:
    """Tenant, workspaces and roles from a verified token."""
    tenant = claims.get(settings.auth_tenant_claim) or settings.auth_default_tenant
    if not tenant:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Token carries no tenant")
    raw = claims.get(settings.auth_workspaces_claim)
    if isinstance(raw, str):
        workspaces = [w.strip() for w in raw.split(",") if w.strip()]
    elif isinstance(raw, list):
        workspaces = [str(w) for w in raw if w]
    else:
        workspaces = []
    return UserContext(
        tenant_id=str(tenant),
        user_id=claims.get("sub"),
        workspace_ids=workspaces or [DEFAULT_WORKSPACE],
        roles=list(claims.get("cognito:groups") or ["member"]),
    )


async def get_user_context(
    authorization: Optional[str] = Header(default=None),
) -> UserContext:
    # Local development: no Cognito to call, and tools (ask.sh, the notebook)
    # send no token. A configured pool is still enforced when a token is sent.
    if settings.is_local and (not authorization or cognito_issuer() is None):
        return _dev_context()

    if not authorization or not authorization.startswith("Bearer "):
        raise _unauthorized("Missing bearer token")
    return context_from_claims(verify_token(authorization.removeprefix("Bearer ").strip()))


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
