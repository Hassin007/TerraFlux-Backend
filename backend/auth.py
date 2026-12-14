"""Verify Firebase identity and enforce TerraFlux's invite list."""

import json
import logging
from dataclasses import dataclass
from threading import Lock
from typing import Annotated

import firebase_admin
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from firebase_admin import auth, credentials, exceptions
from google.auth.exceptions import GoogleAuthError

from backend.config import settings


@dataclass(frozen=True)
class Account:
    uid: str
    email: str


bearer = HTTPBearer(auto_error=False)
_app_lock = Lock()
_app_name = "terraflux-auth"
logger = logging.getLogger(__name__)


def firebase_app():
    if not settings.FIREBASE_PROJECT_ID:
        raise ValueError("FIREBASE_PROJECT_ID is required")
    with _app_lock:
        try:
            return firebase_admin.get_app(_app_name)
        except ValueError:
            pass
        credential = None
        if settings.FIREBASE_ADMIN_CREDENTIALS_JSON:
            data = json.loads(settings.FIREBASE_ADMIN_CREDENTIALS_JSON)
            if data.get("project_id") != settings.FIREBASE_PROJECT_ID:
                raise ValueError("Firebase Admin credentials must match FIREBASE_PROJECT_ID")
            credential = credentials.Certificate(data)
        return firebase_admin.initialize_app(
            credential=credential,
            options={"projectId": settings.FIREBASE_PROJECT_ID, "httpTimeout": 10},
            name=_app_name,
        )


def require_account(
    request: Request,
    token: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Account:
    if token is None:
        raise HTTPException(401, "Sign in to continue.", headers={"WWW-Authenticate": "Bearer"})
    try:
        claims = auth.verify_id_token(token.credentials, app=firebase_app(), check_revoked=True)
    except (auth.InvalidIdTokenError, auth.RevokedIdTokenError, auth.UserDisabledError,
            auth.UserNotFoundError):
        raise HTTPException(401, "Sign in again to continue.", headers={"WWW-Authenticate": "Bearer"}) from None
    except (ValueError, OSError, GoogleAuthError, exceptions.FirebaseError) as exc:
        logger.warning("Firebase sign-in verification unavailable (%s)", type(exc).__name__)
        raise HTTPException(503, "Sign-in verification is unavailable.") from None

    email = (claims.get("email") or "").strip().casefold()
    if (
        claims.get("firebase", {}).get("sign_in_provider") != "google.com"
        or claims.get("email_verified") is not True
        or email not in settings.FIREBASE_INVITED_EMAILS
    ):
        raise HTTPException(403, "This Google account hasn't been invited to TerraFlux.")
    account = Account(uid=claims["uid"], email=email)
    request.state.account = account
    return account


SignedInAccount = Annotated[Account, Depends(require_account)]
