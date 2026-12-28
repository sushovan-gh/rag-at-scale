"""Document-level Access Control List (ACL) policy and Qdrant pre-filter builder.

Why pre-filtering inside Qdrant (and never post-filtering in Python):
1. Security: unauthorized chunks never leave the vector database.
2. Recall: post-filtering top-k results drops unauthorized hits after search,
   often leaving fewer than k (or zero) results even when authorized documents
   exist. Qdrant evaluates payload filters during HNSW graph traversal using
   the keyword index on `allowed_users`, preserving top-k recall.
3. Fail-closed: unknown users raise ValueError instead of falling back to an
   unfiltered query.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

VALID_USERS: frozenset[str] = frozenset({"alice", "bob", "admin"})
ADMIN_USER: str = "admin"
ACL_PAYLOAD_FIELD: str = "allowed_users"


@dataclass(frozen=True)
class AclFilterSpec:
    """Transport-independent representation of a Qdrant payload pre-filter.

    Why keep a pure-Python spec alongside `to_qdrant_filter`:
    Allows deterministic unit testing of ACL policy without requiring a running
    Qdrant instance or even third-party client imports.
    """

    field: str
    match_value: str


def validate_user(user_id: str) -> str:
    """Validate and normalize a user identifier, failing closed on unknowns."""
    normalized = user_id.strip().lower()
    if normalized not in VALID_USERS:
        raise ValueError(
            f"Unknown user_id={user_id!r}. Allowed users: {sorted(VALID_USERS)}"
        )
    return normalized


def normalize_allowed_users(owner_id: str, allowed_users: list[str]) -> list[str]:
    """Ensure ACL metadata is valid and always includes the document owner.

    Why: an owner who cannot read their own ingested document is almost always
    a caller bug; normalizing here keeps stored payloads consistent.
    """
    owner = validate_user(owner_id)
    cleaned = {validate_user(u) for u in allowed_users}
    cleaned.add(owner)
    return sorted(cleaned)


def build_acl_filter_spec(user_id: str) -> AclFilterSpec | None:
    """Return the pre-filter spec for `user_id`, or None for admin full access.

    Admin bypass is an explicit policy branch — never an accidental fallback.
    """
    user = validate_user(user_id)
    if user == ADMIN_USER:
        return None
    return AclFilterSpec(field=ACL_PAYLOAD_FIELD, match_value=user)


def payload_matches_acl(payload: Mapping[str, Any], user_id: str) -> bool:
    """Evaluate the exact same ACL rule in pure Python (for tests/auditing)."""
    spec = build_acl_filter_spec(user_id)
    if spec is None:
        return True
    allowed = payload.get(spec.field)
    if not isinstance(allowed, (list, tuple, set, frozenset)):
        return False
    return spec.match_value in allowed


def to_qdrant_filter(user_id: str) -> Any:
    """Convert the ACL policy for `user_id` into a `qdrant_client.models.Filter`.

    Returns None only for `admin`, which Qdrant treats as unrestricted search.
    """
    spec = build_acl_filter_spec(user_id)
    if spec is None:
        return None

    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(
                key=spec.field,
                match=models.MatchValue(value=spec.match_value),
            )
        ]
    )
