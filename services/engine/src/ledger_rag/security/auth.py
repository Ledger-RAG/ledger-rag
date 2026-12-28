import asyncio
import hmac
from collections.abc import Mapping
from typing import Any

import jwt
import structlog
from fastapi import HTTPException
from jwt import PyJWKClient
from pydantic import ValidationError

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Principal

logger = structlog.get_logger(__name__)
MAX_ROLE_CLAIMS = 32
MAX_GROUP_CLAIMS = 128
# PyJWT does not name the claim on these; a missing claim carries its own name.
_REJECTED_CLAIMS: dict[type[jwt.PyJWTError], str] = {
    jwt.InvalidIssuerError: "iss",
    jwt.InvalidAudienceError: "aud",
    jwt.ExpiredSignatureError: "exp",
    jwt.ImmatureSignatureError: "nbf",
}


def _claim(claims: Mapping[str, Any], name: str) -> Any:
    """An exact claim name first (URL-shaped names contain dots), then a dotted path."""
    if name in claims:
        return claims[name]
    node: Any = claims
    for part in name.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


class Authenticator:
    def __init__(self, settings: Settings, *, required_scopes: tuple[str, ...] = ()) -> None:
        self.settings = settings
        self.required_scopes = required_scopes
        self.jwks = (
            PyJWKClient(settings.oidc_jwks_url, cache_jwk_set=True, lifespan=300, timeout=5)
            if settings.auth_mode == "oidc"
            else None
        )

    async def authenticate(self, authorization: str | None) -> Principal:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                401, "Bearer authentication required", headers={"WWW-Authenticate": "Bearer"}
            )
        token = authorization[7:]
        if not token or len(token) > 16384:
            raise HTTPException(401, "Invalid credentials")
        if self.settings.auth_mode == "demo":
            secret = self.settings.demo_token
            if secret is None or not hmac.compare_digest(
                token.encode(), secret.get_secret_value().encode()
            ):
                raise HTTPException(401, "Invalid credentials")
            return Principal(
                subject="demo-user",
                tenant_id=self.settings.demo_tenant,
                roles=["reader", "admin", "voice"],
                groups=list(self.settings.demo_groups),
            )
        try:
            assert self.jwks is not None
            key = await asyncio.to_thread(self.jwks.get_signing_key_from_jwt, token)
            claims = jwt.decode(
                token,
                key.key,
                algorithms=["RS256", "ES256"],
                issuer=self.settings.oidc_issuer,
                audience=self.settings.oidc_audience,
                options={"require": ["exp", "iat", "sub", "iss", "aud"]},
                leeway=10,
            )
        except jwt.PyJWKClientConnectionError as exc:
            raise HTTPException(503, "Identity provider unavailable") from exc
        except jwt.PyJWTError as exc:
            # Error class and claim name only: token contents are never logged.
            logger.warning(
                "oidc_token_rejected",
                error_class=type(exc).__name__,
                claim=getattr(exc, "claim", None) or _REJECTED_CLAIMS.get(type(exc)),
            )
            raise HTTPException(401, "Invalid credentials") from exc
        subject = claims.get("sub")
        scope = claims.get("scope", "")
        if self.required_scopes and (
            not isinstance(scope, str) or not set(self.required_scopes).issubset(scope.split())
        ):
            raise HTTPException(403, "Required MCP scope missing")
        tenant = _claim(claims, self.settings.oidc_tenant_claim)
        if tenant is None:
            tenant = self.settings.oidc_default_tenant or None
        if tenant is None:
            logger.warning(
                "oidc_token_rejected",
                error_class="MissingTenantClaim",
                claim=self.settings.oidc_tenant_claim,
            )
        roles = _claim(claims, self.settings.oidc_roles_claim)
        groups = _claim(claims, self.settings.oidc_groups_claim)
        roles = [] if roles is None else roles
        groups = [] if groups is None else groups
        if (
            not isinstance(subject, str)
            or not isinstance(tenant, str)
            or not isinstance(roles, list)
            or not all(isinstance(role, str) for role in roles)
            or not isinstance(groups, list)
            or not all(isinstance(group, str) for group in groups)
        ):
            raise HTTPException(401, "Invalid identity claims")
        # Groups become Qdrant filter terms; bound them before any further work.
        if len(roles) > MAX_ROLE_CLAIMS or len(groups) > MAX_GROUP_CLAIMS:
            logger.warning("oidc_claims_rejected", reason="too_many_values")
            raise HTTPException(401, "Invalid identity claims")
        try:
            return Principal(subject=subject, tenant_id=tenant, roles=roles, groups=groups)
        except ValidationError as exc:
            # Field names only: claim values may be personal or attacker-controlled.
            fields = sorted({str(error["loc"][0]) for error in exc.errors(include_input=False)})
            logger.warning("oidc_claims_rejected", reason="invalid_values", fields=fields)
            raise HTTPException(401, "Invalid identity claims") from None
