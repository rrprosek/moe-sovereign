import fnmatch
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import config
import state
import services.inference as inference
from admin_ui.model_blocks import clear_connection_blocks
from services import model_availability as ma


class _FakeRedis:
    def __init__(self):
        self.data = {}

    async def set(self, key, value, ex=None):
        self.data[key] = (value, ex)

    async def mget(self, keys):
        return [self.data.get(k, (None,))[0] for k in keys]

    async def get(self, key):
        return self.data.get(key, (None,))[0]

    async def delete(self, key):
        self.data.pop(key, None)

    async def scan_iter(self, match):
        for key in list(self.data):
            if fnmatch.fnmatchcase(key, match):
                yield key


class _HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"Error code: {status} - provider says no")
        self.status_code = status


@pytest.fixture
def redis(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(state, "redis_client", fake, raising=False)
    return fake


def test_status_detection_and_block_ids():
    assert ma.http_status(_HTTPError(402)) == 402
    assert ma.http_status(Exception("HTTP 404 model not found")) == 404
    assert ma.http_status(SimpleNamespace(response=SimpleNamespace(status_code=403))) == 403
    assert ma.http_status(TimeoutError("read timed out")) is None
    assert ma.block_seconds(402) == config.MODEL_UNAVAILABLE_TTL_S
    assert ma.block_seconds(429) == config.MODEL_RATE_LIMIT_TTL_S
    assert ma.block_seconds(500) == 0
    assert ma.availability_id("m", "ep") == "m@ep"
    assert ma.availability_id("m", "ep", owner="u1") == "user:u1:m@ep"


@pytest.mark.asyncio
async def test_mark_failed_blocks_only_rejections_and_honours_zero_ttl(redis, monkeypatch):
    assert await ma.mark_failed("m@ep", TimeoutError("read timed out")) == 0
    assert await ma.mark_failed("m@ep", _HTTPError(402)) == config.MODEL_UNAVAILABLE_TTL_S
    assert await ma.unavailable(["m@ep", "other@ep"]) == {"m@ep"}

    monkeypatch.setattr(ma, "MODEL_RATE_LIMIT_TTL_S", 0)
    assert await ma.mark_failed("x@ep", _HTTPError(429)) == 0
    assert await ma.unavailable(["x@ep"]) == set()



@pytest.mark.asyncio
async def test_admin_clears_only_rejections_of_that_users_connection(redis):
    blocks = {
        ("a", "u1", "work", 402), ("b", "u1", "work", 404),
        ("c", "u1", "work", 429), ("a", "u1", "home", 402), ("a", "u2", "work", 402),
    }
    for model, owner, conn, status in blocks:
        await ma.mark_failed(ma.availability_id(model, conn, owner=owner), _HTTPError(status))
    await ma.mark_failed(ma.availability_id("a", "work"), _HTTPError(402))

    assert await clear_connection_blocks(redis, "u1", "work") == 2
    left = {ma.availability_id(m, c, owner=o) for m, o, c, _ in blocks} | {"a@work"}
    assert await ma.unavailable(sorted(left)) == left - {"user:u1:a@work", "user:u1:b@work"}

def _patch_invoke(monkeypatch, primary_errors, fallback_error=None):
    """Primary raises the given errors in turn (None = answer); fallback answers or raises."""
    calls = {"primary": 0}
    errors = list(primary_errors)

    async def fake_ainvoke(llm, prompt, *, endpoint, model, stage, context):
        if endpoint == "https://api.example.com/v1":
            calls["primary"] += 1
            err = errors.pop(0) if errors else None
            if err is not None:
                raise err
            return SimpleNamespace(content="primary answer")
        if fallback_error is not None:
            raise fallback_error
        return SimpleNamespace(content="fallback answer")

    async def passthrough(coro, *_args, **_kwargs):
        return await coro

    monkeypatch.setattr(inference, "_audited_ainvoke", fake_ainvoke)
    monkeypatch.setattr(inference, "wait_for_budget", passthrough)
    monkeypatch.setattr(inference, "sleep_with_budget", AsyncMock())
    monkeypatch.setattr(inference, "_is_external_endpoint_url", lambda _url: True)
    monkeypatch.setattr(inference, "_get_fallback_llm", AsyncMock(return_value=object()))
    monkeypatch.setattr(inference, "_FALLBACK_ENABLED", True)
    monkeypatch.setattr(inference, "_FALLBACK_NODE", "fallback-node")
    monkeypatch.setattr(inference, "_FALLBACK_MODEL", "fallback-model")
    monkeypatch.setattr(inference, "_FALLBACK_MODEL_SECOND", "")
    monkeypatch.setattr(inference, "_degraded_endpoints", {})
    monkeypatch.setattr(config, "_ENDPOINT_RETRY_COUNT", 3)
    return calls


async def _invoke():
    return await inference._invoke_llm_with_fallback(
        object(), "https://api.example.com/v1", "hi", model="cloud-model",
        availability_id="user:u1:cloud-model@own-cloud",
    )


@pytest.mark.asyncio
async def test_rejected_primary_is_blocked_not_the_failed_fallback(redis, monkeypatch):
    _patch_invoke(monkeypatch, [_HTTPError(402)] * 3, fallback_error=_HTTPError(404))
    with pytest.raises(_HTTPError):
        await _invoke()
    assert {k: v for k, (v, _ttl) in redis.data.items()} == {
        "moe:model_unavailable:user:u1:cloud-model@own-cloud": "402",
    }


@pytest.mark.asyncio
async def test_rate_limit_blocks_only_after_the_retries_are_used_up(redis, monkeypatch):
    _patch_invoke(monkeypatch, [_HTTPError(429), None])
    res, used_fallback = await _invoke()
    assert (res.content, used_fallback) == ("primary answer", False)
    assert redis.data == {}

    _patch_invoke(monkeypatch, [_HTTPError(429)] * 3)
    res, used_fallback = await _invoke()
    assert used_fallback is True
    assert await ma.unavailable(["user:u1:cloud-model@own-cloud"]) == {"user:u1:cloud-model@own-cloud"}


@pytest.mark.asyncio
async def test_persistent_rejection_goes_to_the_fallback_without_retries(redis, monkeypatch):
    calls = _patch_invoke(monkeypatch, [_HTTPError(402)] * 3)
    res, used_fallback = await _invoke()
    assert (res.content, used_fallback) == ("fallback answer", True)
    assert calls["primary"] == 1


def _expert_state():
    return {
        "input": "Explain TCP",
        "plan": [{"id": "task-1", "category": "general", "task": "Explain TCP"}],
        "user_experts": {"general": [{"model": "chat-model", "endpoint": "EP", "enabled": True}]},
        "chat_history": [],
        "mode": "default",
        "conflict_registry": [],
        "complexity_level": "moderate",
        "user_id": "u1",
    }


class _RejectingClient:
    def __init__(self, *_args, **_kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def post(self, *_args, **_kwargs):
        def raise_for_status():
            raise _HTTPError(404)
        return SimpleNamespace(raise_for_status=raise_for_status)


async def _run_expert(api_type, invoke):
    import asyncio
    from unittest.mock import patch
    from graph.expert import expert_worker

    node = {"name": "EP", "url": "http://node.example/v1", "token": "t", "api_type": api_type, "timeout": 1}
    with patch("graph.expert._invoke_llm_with_fallback", invoke), \
         patch("graph.expert._get_expert_score", AsyncMock(return_value=0.8)), \
         patch("graph.expert.assign_gpu", AsyncMock(return_value=0)), \
         patch("context_budget.get_model_ctx_async", AsyncMock(return_value=32768)), \
         patch("graph.expert._select_node", AsyncMock(return_value=node)), \
         patch("graph.expert.httpx.AsyncClient", _RejectingClient):
        await asyncio.wait_for(expert_worker(_expert_state()), timeout=5.0)


@pytest.mark.asyncio
async def test_expert_reports_native_rejections_and_leaves_fallback_errors_to_inference(redis):
    # OpenAI-compatible path: inference reports the primary itself, so a raised
    # (possibly fallback) error must not be attributed to the primary again.
    invoke = AsyncMock(side_effect=_HTTPError(404))
    await _run_expert("openai", invoke)
    assert invoke.await_args.kwargs["availability_id"] == "chat-model@EP"
    assert redis.data == {}

    # Native Ollama path bypasses inference: the expert reports the rejection.
    await _run_expert("ollama", AsyncMock())
    assert await ma.unavailable(["chat-model@EP"]) == {"chat-model@EP"}
