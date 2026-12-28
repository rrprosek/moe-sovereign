"""Clears the dynamic router's provider blocks of a user's connection.

The orchestrator (services/model_availability.py) blocks a model for a while
after its provider rejected a call. Keys of models on a user's own connection
look like ``moe:model_unavailable:user:{user_id}:{model}@{connection}`` and hold
the HTTP status. The admin image cannot import services/, so the key format is
mirrored here (tests/test_model_availability.py checks both stay in sync).

Saving, testing or refreshing a connection means the user just fixed or checked
it (new key, topped-up credits, refreshed model list), so 401/402/403/404 blocks
are lifted. Rate-limit blocks (429) stay: a successful test does not end the
provider's throttle.
"""
from __future__ import annotations

KEY_PREFIX = "moe:model_unavailable:"
CLEARABLE_STATUSES = frozenset({"401", "402", "403", "404"})


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


async def clear_connection_blocks(redis_cli, user_id: str, conn_name: str) -> int:
    """Delete this user's clearable blocks on ``conn_name``; returns how many."""
    if redis_cli is None or not user_id or not conn_name:
        return 0
    prefix = f"{KEY_PREFIX}user:{user_id}:"
    suffix = f"@{conn_name}"
    cleared = 0
    async for key in redis_cli.scan_iter(match=prefix + "*"):
        key = _text(key)
        if not key.endswith(suffix):
            continue
        status = await redis_cli.get(key)
        if status is not None and _text(status) in CLEARABLE_STATUSES:
            await redis_cli.delete(key)
            cleared += 1
    return cleared
