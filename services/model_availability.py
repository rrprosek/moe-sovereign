"""Short-lived blocklist for models whose provider rejects every call.

A provider answering 402 (no credits), 401/403 (key not allowed) or 404 (model
not offered) keeps doing so for hours; 429 is a temporary throttle. Experts
report such rejections here and the dynamic router skips blocked models, so
moe-auto templates do not keep routing to them.

Models on a user's private connection are blocked for that user only: another
user's connection of the same name may use a different key with its own credits.
"""
import logging
import re
from typing import Iterable, Optional

import state
from config import MODEL_RATE_LIMIT_TTL_S, MODEL_UNAVAILABLE_TTL_S

logger = logging.getLogger("MOE-SOVEREIGN")

_KEY = "moe:model_unavailable:{}"
_STATUS_RE = re.compile(r"(?:error code|status code|http)\s*:?\s*(\d{3})\b", re.IGNORECASE)
PERSISTENT_STATUSES = frozenset({401, 402, 403, 404})


def availability_id(model: str, endpoint: str, owner: str = "") -> str:
    """Blocklist id of ``model@endpoint``; ``owner`` scopes it to one user's connection."""
    if not model or not endpoint:
        return ""
    base = f"{model}@{endpoint}"
    return f"user:{owner}:{base}" if owner else base


def http_status(exc: BaseException) -> Optional[int]:
    """HTTP status of a provider error, from the exception or its message."""
    code = getattr(exc, "status_code", None)
    if not isinstance(code, int):
        code = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(code, int):
        return code
    match = _STATUS_RE.search(str(exc))
    return int(match.group(1)) if match else None


def is_persistent_rejection(exc: BaseException) -> bool:
    """True for rejections that a retry within seconds cannot fix (401/402/403/404)."""
    return http_status(exc) in PERSISTENT_STATUSES


def block_seconds(status: Optional[int]) -> int:
    if status in PERSISTENT_STATUSES:
        return max(MODEL_UNAVAILABLE_TTL_S, 0)
    if status == 429:
        return max(MODEL_RATE_LIMIT_TTL_S, 0)
    return 0


async def mark_failed(model_id: str, exc: BaseException) -> int:
    """Block ``model_id`` after a provider rejection; returns the block in seconds.

    Errors without a blocking status (timeouts, 5xx, empty answers) are ignored.
    """
    status = http_status(exc)
    ttl = block_seconds(status)
    redis_cli = getattr(state, "redis_client", None)
    if ttl <= 0 or redis_cli is None or not model_id:
        return 0
    try:
        await redis_cli.set(_KEY.format(model_id), str(status), ex=ttl)
    except Exception as e:
        logger.debug("model availability: cannot block %s: %s", model_id, e)
        return 0
    logger.warning("🚧 Model %s skipped by dynamic routing for %d s after HTTP %s", model_id, ttl, status)
    return ttl


async def unavailable(model_ids: Iterable[str]) -> set[str]:
    """Subset of ``model_ids`` that is currently blocked."""
    ids = [m for m in dict.fromkeys(model_ids) if m]
    redis_cli = getattr(state, "redis_client", None)
    if not ids or redis_cli is None:
        return set()
    try:
        values = await redis_cli.mget([_KEY.format(m) for m in ids])
    except Exception as e:
        logger.debug("model availability: lookup failed: %s", e)
        return set()
    return {m for m, v in zip(ids, values) if v is not None}
