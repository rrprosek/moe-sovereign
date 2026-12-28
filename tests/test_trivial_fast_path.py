"""The planner fast-path must remain narrower than precision/retrieval routes."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from graph.expert import expert_worker
from graph.planner import _trivial_fast_path_eligible
from services.trivial_fast_path import (
    has_moe_auto_preflight_expert,
    is_moe_auto_preflight_eligible,
    request_judge_expert,
    trivial_judge_rescue_model,
)


@pytest.mark.parametrize(
    "query",
    [
        "Antworte ausschließlich mit: OK",
        "Say hello in one sentence",
        "Fasse diesen kurzen Satz knapp zusammen",
    ],
)
def test_unambiguous_one_shot_prompt_is_eligible(query):
    assert _trivial_fast_path_eligible(
        {"input": query, "mode": "default"},
        "trivial",
    )


@pytest.mark.parametrize(
    "query",
    [
        "Was ist 2+2?",
        "Berechne 15 Prozent von 80",
        "Was bedeutet § 242 BGB?",
        "Wie ist das Wetter heute?",
        "Suche das neueste Paper zu GraphRAG",
        "Analysiere die angehängte PDF-Datei",
        "Welche Version ist aktuell?",
        "Subnetz für 10.0.0.0/24 berechnen",
        "Welcher Wochentag ist der 29.07.2026?",
        "What is the GCD of 391 and 299?",
    ],
)
def test_precision_current_legal_and_file_prompts_are_not_eligible(query):
    assert not _trivial_fast_path_eligible(
        {"input": query, "mode": "default"},
        "trivial",
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"chat_history": [{"role": "user", "content": "Earlier"}]},
        {"images": ["data:image/png;base64,abc"]},
        {"attachments": [{"name": "a.txt"}]},
        {"system_prompt": "Use this project context"},
        {"tools": [{"type": "function"}]},
        {"user_experts": {"legal_advisor": {}}},
        {"mode": "code"},
    ],
)
def test_contextual_or_specialized_requests_are_not_eligible(extra):
    state = {"input": "Antworte mit OK", "mode": "default", **extra}
    assert not _trivial_fast_path_eligible(state, "trivial")


def test_only_trivial_complexity_is_eligible():
    assert not _trivial_fast_path_eligible(
        {"input": "Antworte mit OK", "mode": "default"},
        "moderate",
    )


def test_moe_auto_preflight_matches_graph_gate_for_safe_prompt():
    assert is_moe_auto_preflight_eligible(
        "Antworte ausschließlich mit: OK",
        "trivial",
        mode="auto",
        has_history=False,
        has_multimodal=False,
        system_prompt="",
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"has_history": True},
        {"has_multimodal": True},
        {"system_prompt": "Project context"},
        {"tools": [{"type": "function"}]},
        {"files": [{"id": "file-1"}]},
        {"mode": "agent_orchestrated"},
        {"mode": "research"},
    ],
)
def test_moe_auto_preflight_keeps_contextual_requests_on_full_path(extra):
    kwargs = {
        "mode": "default",
        "has_history": False,
        "has_multimodal": False,
        "system_prompt": "",
        **extra,
    }
    assert not is_moe_auto_preflight_eligible(
        "Antworte ausschließlich mit: OK",
        "trivial",
        **kwargs,
    )


_GENERAL = [{"model": "gemma3:12b", "endpoint": "gpu-1"}]


@pytest.mark.parametrize(
    ("catalog", "scope", "expected"),
    [
        pytest.param({"general": _GENERAL}, {}, True, id="global-general"),
        pytest.param({"code": _GENERAL}, {}, True, id="first-category-fallback"),
        pytest.param({}, {}, False, id="template-only-install"),
        pytest.param({"general": [{**_GENERAL[0], "enabled": False}]}, {}, False, id="disabled"),
        pytest.param({"general": []}, {}, False, id="empty-category"),
        pytest.param({"general": _GENERAL}, {"user_conns_only": True}, False, id="user-conns-only"),
        pytest.param({"general": _GENERAL}, {"free_only": True}, False, id="free-only"),
        pytest.param({"general": _GENERAL}, {"local_only": True}, False, id="local-only"),
    ],
)
def test_moe_auto_preflight_only_uses_the_catalog_within_the_key_scope(catalog, scope, expected):
    assert has_moe_auto_preflight_expert(catalog, "general", **scope) is expected


def test_chat_pipeline_consumes_preflight_before_dynamic_and_template_resolution():
    source = (
        Path(__file__).parents[1] / "services" / "pipeline" / "chat.py"
    ).read_text(encoding="utf-8")
    preflight = source.index("_moe_auto_trivial_preflight = is_moe_auto_preflight_eligible(")
    dynamic = source.index("dynamic_tmpl = await get_dynamic_template(")
    template_resolution = source.index("if _moe_auto_trivial_preflight:", dynamic)
    assert preflight < dynamic < template_resolution
    assert "and not _moe_auto_trivial_preflight" in source[preflight:dynamic]
    assert "not has_moe_auto_preflight_expert(" in source[preflight:dynamic]
    assert "user_experts = {}" in source[template_resolution:]


def test_planner_fast_path_propagates_all_downstream_skip_flags():
    source = (
        Path(__file__).parents[1] / "graph" / "planner.py"
    ).read_text(encoding="utf-8")
    state_update = source.index("_complexity_state_update = {")
    fast_path = source.index("# ── Trivial fast-path", state_update)
    fast_return = source.index("**_complexity_state_update", fast_path)
    assert '"skip_research":' in source[state_update:fast_path]
    assert '"skip_graph":' in source[state_update:fast_path]
    assert '"skip_thinking":' in source[state_update:fast_path]
    assert state_update < fast_path < fast_return
    assert '"trivial_fast_path": True' in source[fast_return:]


def test_merger_does_not_rejudge_short_trivial_direct_answer():
    source = (
        Path(__file__).parents[1] / "graph" / "synthesis.py"
    ).read_text(encoding="utf-8")
    direct_gate = source.index("_is_trivial_direct = (")
    refinement = source.index("if _max_refine > 0 and expert_results:", direct_gate)
    response_gate = source.index("_single_expert_modes =", refinement)
    assert "len(ensemble_results) == 1" in source[direct_gate:refinement]
    assert "expert_results = [ensemble_results[0]]" in source[direct_gate:refinement]
    assert "_max_refine = 0" in source[direct_gate:refinement]
    assert '"auto"' in source[response_gate:response_gate + 100]
    assert "or _is_trivial_direct" in source[response_gate:]
    assert '"verified_single_expert"' in source[response_gate:]
    assert "_enforce_direct_response(" in source[response_gate:]
    assert "**_trust_state" in source[response_gate:]


_TEMPLATE = {"general": [{"model": "kimi-k3", "endpoint": "ollama-cloud"}]}


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        pytest.param({"mode": "auto", "user_experts": _TEMPLATE}, True, id="moe-auto-template"),
        pytest.param({"mode": "default", "user_experts": _TEMPLATE}, False, id="explicit-template"),
        pytest.param(
            {"mode": "auto", "user_experts": {"code": _TEMPLATE["general"]}}, False,
            id="no-general-expert",
        ),
        pytest.param(
            {"mode": "auto", "user_experts": {"general": [{"model": "m", "enabled": False}]}},
            False, id="general-disabled",
        ),
    ],
)
def test_moe_auto_template_needs_enabled_fast_path_expert(extra, expected):
    state = {"input": "TEST OK", **extra}
    assert _trivial_fast_path_eligible(state, "trivial", "general") is expected


_SERVERS = [{"name": "gpu-1", "url": "http://10.0.0.5:11434/v1"}]


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        pytest.param({}, {"model": "judge", "endpoint": "gpu-0", "_tier": 1}, id="global-judge"),
        pytest.param(
            {"judge_model_override": "tj", "judge_url_override": "http://10.0.0.5:11434"},
            {"model": "tj", "endpoint": "gpu-1", "_tier": 1}, id="template-judge-on-server",
        ),
        pytest.param(
            {"judge_model_override": "tj"}, {"model": "tj", "endpoint": "", "_tier": 1},
            id="template-judge-floating",
        ),
    ],
)
def test_rescue_uses_the_judge_the_request_synthesises_with(state, expected):
    assert request_judge_expert(state, "judge", "gpu-0", _SERVERS) == expected


def test_template_judge_on_a_user_connection_is_called_directly():
    cfg = request_judge_expert(
        {"judge_model_override": "tj", "judge_url_override": "https://api.example.com/v1",
         "judge_token_override": "sk-user"},
        "judge", "gpu-0", _SERVERS,
    )
    assert cfg["_user_conn_url"] == "https://api.example.com/v1"
    assert cfg["_user_conn_token"] == "sk-user"
    assert cfg["_user_conn_api_type"] == "openai"


_FAILED = [
    {"res": "[kimi-k3 ERROR]: Error code: 402 - Payment Required", "model_cat": None},
    {"res": "[kimi-k3.1-pro ERROR]: Error code: 402 - Payment Required", "model_cat": None},
]
_TRIVIAL_STATE = {"trivial_fast_path": True, "complexity_level": "trivial"}
_JUDGE = {"model": "qwen4:35b-a3b", "endpoint": "", "_tier": 1}
_USER_CONNS_ONLY = {**_TRIVIAL_STATE, "user_permissions": {"moe_mode": ["moe-auto:user-conns-only"]}}


def test_trivial_task_without_any_expert_answer_falls_back_to_the_judge():
    assert trivial_judge_rescue_model(_TRIVIAL_STATE, _FAILED, _JUDGE) == _JUDGE


def test_user_conns_only_key_is_rescued_by_a_judge_on_its_connection():
    judge = {**_JUDGE, "_user_conn_url": "https://api.example.com/v1"}
    assert trivial_judge_rescue_model(_USER_CONNS_ONLY, _FAILED, judge) == judge


@pytest.mark.parametrize(
    ("state", "results", "judge"),
    [
        pytest.param(
            _TRIVIAL_STATE,
            [*_FAILED, {"res": "[KIMI-K3 / general]: TEST OK", "model_cat": "kimi-k3::general"}],
            _JUDGE, id="one-expert-answered",
        ),
        pytest.param(
            _TRIVIAL_STATE,
            [{"res": "The log said [x ERROR]: disk full", "model_cat": "kimi-k3::general"}],
            _JUDGE, id="answer-quoting-an-error",
        ),
        pytest.param({**_TRIVIAL_STATE, "trivial_fast_path": False}, _FAILED, _JUDGE, id="planned-task"),
        pytest.param(_USER_CONNS_ONLY, _FAILED, _JUDGE, id="user-conns-only-global-judge"),
        pytest.param(
            _TRIVIAL_STATE, [{"res": "[qwen4:35b-a3b ERROR]: VRAM/HTTP", "model_cat": None}],
            _JUDGE, id="judge-failed-already",
        ),
        pytest.param(_TRIVIAL_STATE, [], _JUDGE, id="no-expert-ran"),
        pytest.param(_TRIVIAL_STATE, _FAILED, None, id="no-judge"),
    ],
)
def test_trivial_rescue_only_replaces_a_task_without_any_answer(state, results, judge):
    assert trivial_judge_rescue_model(state, results, judge) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("judge_state", "judge"),
    [
        pytest.param({}, "qwen4:35b-a3b", id="global-judge"),
        pytest.param({"judge_model_override": "tmpl-judge"}, "tmpl-judge", id="template-judge"),
    ],
)
async def test_trivial_task_is_answered_by_the_judge_when_every_expert_fails(judge_state, judge):
    async def invoke(llm, url, messages, **kwargs):
        if kwargs["model"] != judge:
            raise RuntimeError("Error code: 402 - Payment Required")
        return SimpleNamespace(content="TEST OK", usage_metadata={"input_tokens": 1, "output_tokens": 1}), False

    state = {
        "input": "TEST OK", "mode": "auto", "chat_history": [], "conflict_registry": [],
        "plan": [{"id": "task-1", "category": "general", "task": "TEST OK"}],
        "user_experts": {"general": [{"model": "kimi-k3", "endpoint": "cloud", "_tier": 1}]},
        "trivial_fast_path": True, "complexity_level": "trivial", "force_tier1": True,
        **judge_state,
    }
    with patch("config.JMOE_DEBATE_ENABLED", False), \
         patch("graph.expert.JUDGE_MODEL", "qwen4:35b-a3b"), \
         patch("graph.expert._invoke_llm_with_fallback", invoke), \
         patch("graph.expert._get_expert_score", AsyncMock(return_value=0.8)), \
         patch("graph.expert.assign_gpu", AsyncMock(return_value=0)), \
         patch("context_budget.get_model_ctx_async", AsyncMock(return_value=32768)), \
         patch("graph.expert._select_node", AsyncMock(return_value={
             "name": "local", "url": "http://127.0.0.1:9/v1", "token": "t", "api_type": "openai"})):
        result = await asyncio.wait_for(expert_worker(state), timeout=3.0)

    assert result["expert_results"][0].startswith("[kimi-k3 ERROR]")
    assert result["expert_results"][-1].startswith(f"[{judge.upper()} / general]: TEST OK")
    assert result["task_events"][0]["status"] == "completed"
