"""Amazon Cognito sign-in for the UI, with nothing but the standard library.

The user pool's public app client (no secret) allows USER_PASSWORD_AUTH and
REFRESH_TOKEN_AUTH through Cognito's JSON API, which needs no AWS
credentials or SDK. The UI sends the ID token to the API, which verifies it
and reads the tenant from its `custom:tenant_id` claim (an access token
carries custom attributes only through an extra Lambda trigger).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

TIMEOUT = 10


class AuthError(Exception):
    """Sign-in refused: the message is safe to show the user."""


@dataclass
class Tokens:
    id_token: str
    refresh_token: Optional[str]
    expires_at: float

    @property
    def expired(self) -> bool:
        return time.time() > self.expires_at - 60      # refresh a minute early


@dataclass
class NewPasswordRequired:
    """First sign-in of an admin-created user: set a permanent password."""
    username: str          # what the user typed (their email)
    session: str
    user_id: str = ""      # Cognito's username for the challenge (USER_ID_FOR_SRP)


class CognitoClient:
    def __init__(self, region: str, client_id: str):
        self.url = f"https://cognito-idp.{region}.amazonaws.com/"
        self.client_id = client_id

    def _call(self, action: str, body: dict) -> dict:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/x-amz-json-1.1",
                     "X-Amz-Target": f"AWSCognitoIdentityProviderService.{action}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            error = json.loads(exc.read() or b"{}")
            kind = str(error.get("__type", "")).split("#")[-1]
            if kind in ("NotAuthorizedException", "UserNotFoundException"):
                # Cognito's own message says which: a wrong password, an expired
                # temporary password, an expired sign-in session. With
                # prevent_user_existence_errors it never reveals whether a user exists.
                raise AuthError(error.get("message") or "Wrong username or password.") from None
            if kind == "PasswordResetRequiredException":
                raise AuthError("Your password must be reset by an administrator.") from None
            if kind == "InvalidPasswordException":
                raise AuthError(error.get("message", "That password does not meet the policy.")) from None
            raise AuthError(f"Sign-in failed ({kind or exc.code}).") from None
        except urllib.error.URLError as exc:
            raise AuthError(f"Cannot reach Cognito ({exc.reason}).") from None

    def _tokens(self, result: dict, refresh_token: Optional[str] = None) -> Tokens:
        auth = result["AuthenticationResult"]
        return Tokens(id_token=auth["IdToken"],
                      refresh_token=auth.get("RefreshToken", refresh_token),
                      expires_at=time.time() + int(auth.get("ExpiresIn", 3600)))

    def sign_in(self, username: str, password: str) -> Tokens | NewPasswordRequired:
        result = self._call("InitiateAuth", {
            "AuthFlow": "USER_PASSWORD_AUTH", "ClientId": self.client_id,
            "AuthParameters": {"USERNAME": username, "PASSWORD": password}})
        if result.get("ChallengeName") == "NEW_PASSWORD_REQUIRED":
            # The pool signs in by email, but the challenge must name the user by
            # Cognito's own username, which it returns as USER_ID_FOR_SRP.
            user_id = result.get("ChallengeParameters", {}).get("USER_ID_FOR_SRP") or username
            return NewPasswordRequired(username=username, session=result["Session"], user_id=user_id)
        if "AuthenticationResult" not in result:
            raise AuthError(f"Unsupported sign-in step: {result.get('ChallengeName')}.")
        return self._tokens(result)

    def set_new_password(self, challenge: NewPasswordRequired, new_password: str) -> Tokens:
        result = self._call("RespondToAuthChallenge", {
            "ChallengeName": "NEW_PASSWORD_REQUIRED", "ClientId": self.client_id,
            "Session": challenge.session,
            "ChallengeResponses": {"USERNAME": challenge.user_id or challenge.username,
                                   "NEW_PASSWORD": new_password}})
        return self._tokens(result)

    def refresh(self, tokens: Tokens) -> Tokens:
        if not tokens.refresh_token:
            raise AuthError("Session expired; sign in again.")
        result = self._call("InitiateAuth", {
            "AuthFlow": "REFRESH_TOKEN_AUTH", "ClientId": self.client_id,
            "AuthParameters": {"REFRESH_TOKEN": tokens.refresh_token}})
        return self._tokens(result, refresh_token=tokens.refresh_token)
