"""The UI's Cognito sign-in client, with Cognito's JSON API faked."""

import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "apps" / "ui"))
import cognito  # noqa: E402
from cognito import AuthError, CognitoClient, NewPasswordRequired, Tokens  # noqa: E402


class FakeCognito:
    """Answers urlopen with canned responses and records the requests."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, request, timeout=None):
        self.calls.append((request.get_header("X-amz-target"), json.loads(request.data)))
        status, body = self.responses.pop(0)
        if status != 200:
            raise urllib.error.HTTPError(request.full_url, status, "error", {}, io.BytesIO(json.dumps(body).encode()))
        return io.BytesIO(json.dumps(body).encode())


AUTH = {"AuthenticationResult": {"IdToken": "id-1", "RefreshToken": "refresh-1", "ExpiresIn": 3600}}


@pytest.fixture
def client():
    return CognitoClient("us-east-1", "client-123")


def test_sign_in_returns_tokens(client, monkeypatch):
    fake = FakeCognito((200, AUTH))
    monkeypatch.setattr(cognito.urllib.request, "urlopen", fake)
    tokens = client.sign_in("pharmacist@example.com", "pw")
    assert (tokens.id_token, tokens.refresh_token, tokens.expired) == ("id-1", "refresh-1", False)
    target, body = fake.calls[0]
    assert target.endswith("InitiateAuth") and body["AuthFlow"] == "USER_PASSWORD_AUTH"
    assert body["ClientId"] == "client-123"


def test_first_sign_in_asks_for_a_new_password(client, monkeypatch):
    # The pool signs in by email; the challenge names the user by Cognito's username.
    challenge_reply = {"ChallengeName": "NEW_PASSWORD_REQUIRED", "Session": "s1",
                       "ChallengeParameters": {"USER_ID_FOR_SRP": "5438d488-uuid"}}
    fake = FakeCognito((200, challenge_reply), (200, AUTH))
    monkeypatch.setattr(cognito.urllib.request, "urlopen", fake)
    challenge = client.sign_in("new.user@example.com", "temporary")
    assert isinstance(challenge, NewPasswordRequired) and challenge.username == "new.user@example.com"
    assert client.set_new_password(challenge, "Permanent-1").id_token == "id-1"
    assert fake.calls[1][1]["ChallengeResponses"] == {"USERNAME": "5438d488-uuid", "NEW_PASSWORD": "Permanent-1"}


def test_wrong_password_is_a_readable_error(client, monkeypatch):
    monkeypatch.setattr(cognito.urllib.request, "urlopen",
                        FakeCognito((400, {"__type": "NotAuthorizedException",
                                           "message": "Temporary password has expired and must be reset by an administrator."})))
    with pytest.raises(AuthError, match="Temporary password has expired"):
        client.sign_in("someone", "bad")


def test_refresh_keeps_the_refresh_token(client, monkeypatch):
    fresh = {"AuthenticationResult": {"IdToken": "id-2", "ExpiresIn": 3600}}   # Cognito omits it on refresh
    monkeypatch.setattr(cognito.urllib.request, "urlopen", FakeCognito((200, fresh)))
    tokens = client.refresh(Tokens(id_token="id-1", refresh_token="refresh-1", expires_at=0))
    assert (tokens.id_token, tokens.refresh_token) == ("id-2", "refresh-1")
