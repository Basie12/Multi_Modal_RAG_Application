"""Cognito JWT verification: who may call the API, and which tenant they act as.

Tokens are signed with a key generated here; the user pool's published key
(JWKS) is replaced by its public half, so no network or Cognito is needed.
"""

import asyncio
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

import src.api.deps as deps
from config.settings import settings

POOL, CLIENT, REGION = "us-east-1_TestPool", "test-client-id", "us-east-1"
ISSUER = f"https://cognito-idp.{REGION}.amazonaws.com/{POOL}"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(autouse=True)
def cognito(monkeypatch):
    for name, value in {"environment": "prod", "cognito_user_pool_id": POOL, "cognito_app_client_id": CLIENT,
                        "cognito_region": REGION, "auth_default_tenant": None}.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(deps, "_signing_key", lambda token, issuer: KEY.public_key())


def token(key=KEY, **overrides):
    now = int(time.time())
    claims = {"iss": ISSUER, "sub": "user-123", "token_use": "id", "aud": CLIENT, "iat": now, "exp": now + 3600,
              "custom:tenant_id": "acme", "custom:workspaces": "ws_cardio, ws_onc", "cognito:groups": ["medinfo"]}
    claims.update(overrides)
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm="RS256", headers={"kid": "k1"})


def context(header):
    return asyncio.run(deps.get_user_context(authorization=header))


def test_a_valid_id_token_gives_its_tenant_workspaces_and_groups():
    ctx = context(f"Bearer {token()}")
    assert (ctx.tenant_id, ctx.user_id, ctx.workspace_ids, ctx.roles) == \
        ("acme", "user-123", ["ws_cardio", "ws_onc"], ["medinfo"])


def test_a_valid_access_token_names_the_client_in_client_id():
    ctx = context(f"Bearer {token(token_use='access', aud=None, client_id=CLIENT)}")
    assert ctx.tenant_id == "acme"


@pytest.mark.parametrize("bad, status", [
    ({"key": OTHER_KEY}, 401),                               # signed by someone else
    ({"exp": int(time.time()) - 120}, 401),                  # expired (beyond the 30 s leeway)
    ({"iss": "https://cognito-idp.us-east-1.amazonaws.com/other_pool"}, 401),
    ({"aud": "another-app"}, 401),                           # ID token for another app client
    ({"token_use": "access", "aud": None, "client_id": "another-app"}, 401),
    ({"token_use": None}, 401),                              # not a Cognito token
    ({"custom:tenant_id": None}, 403),                       # verified, but no tenant
])
def test_invalid_tokens_are_refused(bad, status):
    key = bad.pop("key", KEY)
    with pytest.raises(HTTPException) as err:
        context(f"Bearer {token(key=key, **bad)}")
    assert err.value.status_code == status


def test_single_tenant_deployment_can_default_the_tenant(monkeypatch):
    monkeypatch.setattr(settings, "auth_default_tenant", "t_default")
    ctx = context(f"Bearer {token(**{'custom:tenant_id': None, 'custom:workspaces': None})}")
    assert ctx.tenant_id == "t_default" and ctx.workspace_ids == ["ws_default"]


@pytest.mark.parametrize("header", [None, "Basic abc", "Bearer not-a-jwt"])
def test_missing_or_malformed_credentials_are_refused(header):
    with pytest.raises(HTTPException) as err:
        context(header)
    assert err.value.status_code == 401


def test_without_a_user_pool_a_deployed_api_refuses_every_token(monkeypatch):
    monkeypatch.setattr(settings, "cognito_user_pool_id", None)
    with pytest.raises(HTTPException) as err:
        context(f"Bearer {token()}")
    assert err.value.status_code == 401 and "not configured" in err.value.detail


def test_local_development_needs_no_token_but_checks_one_when_a_pool_is_set(monkeypatch):
    monkeypatch.setattr(settings, "environment", "local")
    assert context(None).tenant_id == "t_default"
    with pytest.raises(HTTPException):
        context(f"Bearer {token(key=OTHER_KEY)}")
