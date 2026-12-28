"""Conservative eligibility gates for planner-free trivial requests.

The gate is shared by the API preflight and the graph planner so both layers
make the same decision.  It intentionally favours false negatives: bypassing
the planner is only safe for context-free, non-operational one-shot prompts.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from parsing import _expert_failure_model, _is_expert_failure
from services.endpoint_options import accepts_ollama_options
from services.legal_refs import mentions_statute
from prompts import (
    _DATA_DETECT,
    _FILE_DETECT,
    _LEGAL_DETECT,
    _RESEARCH_DETECT,
)


MATH_SIGNAL_PATTERN = re.compile(
    r'\b(berechne?|berechnung|integral|ableitung|differentialgleichung|löse?|solve|'
    r'calculate|calculation|subnet|cidr|bgp|ospf|hash|checksum|statistics|statistik|'
    r'wie viel|how much|how many|wie viele|convert|umrechnen|prozent|percent|'
    r'gcd|ggt|wochentag|weekday|day of (?:the )?week)\b',
    re.I,
)
CURRENT_INFO_PATTERN = re.compile(
    r'\b(aktuell(?:e[snm]?)?|heute|jetzt|neueste[snm]?|stand\s+\d|'
    r'current|currently|today|latest|recent|news|weather|wetter|'
    r'preis(?:e)?|price(?:s)?|kurs(?:e)?|release|version|präsident|president|'
    r'geschäftsführer|ceo)\b',
    re.I,
)
EXACT_OPERATION_PATTERN = re.compile(
    r'(?:\d[\d.,]*\s*[-+*/^%=]\s*\d)|(?:§+\s*\d+)|'
    r'(?:\b\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?\b)',
    re.I,
)


def is_trivial_fast_path_eligible(
    request_state: Mapping[str, Any],
    complexity: str,
    fast_path_category: str | None = None,
) -> bool:
    """Return whether a request can safely bypass planning/template compilation.

    ``fast_path_category`` admits a ``moe-auto`` template: for a context-free
    one-shot prompt the planner would only pick the template's expert of this
    category, so the planner call can be skipped when one is enabled.
    """
    # ``moe-auto`` enters the graph as mode "auto".  Once its API preflight
    # deliberately skipped dynamic template compilation, that mode is the same
    # context-free execution contract as "default".  All specialized modes
    # (research, plan, agent, code, …) must retain their full planning path.
    if (
        complexity != "trivial"
        or request_state.get("mode", "default") not in ("default", "auto")
    ):
        return False
    if request_state.get("chat_history") or request_state.get("images"):
        return False
    if any(
        request_state.get(key)
        for key in (
            "files",
            "attachments",
            "system_prompt",
            "tools",
            "agentic_iteration",
        )
    ):
        return False
    template_experts = request_state.get("user_experts")
    if template_experts and not (
        request_state.get("mode") == "auto"
        and fast_path_category
        and _has_enabled_model(template_experts.get(fast_path_category))
    ):
        return False
    query = (request_state.get("input") or "").strip()
    if not query:
        return False
    blocked_patterns = (
        MATH_SIGNAL_PATTERN,
        _RESEARCH_DETECT,
        _LEGAL_DETECT,
        _DATA_DETECT,
        _FILE_DETECT,
        CURRENT_INFO_PATTERN,
        EXACT_OPERATION_PATTERN,
    )
    if mentions_statute(query):
        return False
    return not any(pattern.search(query) for pattern in blocked_patterns)


def _has_enabled_model(models: Any) -> bool:
    return any(
        isinstance(expert, Mapping)
        and expert.get("enabled", True)
        and expert.get("model")
        for expert in (models or [])
    )


def fast_path_category(experts: Mapping[str, Any], preferred: str) -> str:
    """Category the planner-free plan uses: ``preferred`` or the first one offered."""
    return preferred if preferred in experts else next(iter(experts), "general")


def has_moe_auto_preflight_expert(
    global_experts: Mapping[str, Any],
    preferred_category: str,
    *,
    user_conns_only: bool = False,
    free_only: bool = False,
    local_only: bool = False,
) -> bool:
    """Return whether the ``moe-auto`` preflight may use the global catalog.

    The preflight replaces the dynamic template with the global
    ``EXPERT_MODELS`` catalog, which knows nothing about a key's routing
    scope. Keys limited to their own connections, to free models or to local
    endpoints therefore keep the scope-aware dynamic router; so do
    installations whose catalog is empty (templates only). The planner can
    still skip its call for them via the template fast path.
    """
    if user_conns_only or free_only or local_only:
        return False
    category = fast_path_category(global_experts, preferred_category)
    return _has_enabled_model(global_experts.get(category))


def _base_url(url: str) -> str:
    return (url or "").rstrip("/").removesuffix("/v1")


def request_judge_expert(
    request_state: Mapping[str, Any],
    judge_model: str,
    judge_endpoint: str,
    servers: Any = (),
) -> dict | None:
    """Expert config for the judge the request synthesises with.

    A template's judge override (model, URL, token) wins over the global
    ``JUDGE_MODEL``/``JUDGE_ENDPOINT``, as in the merger. An override on a
    configured inference server keeps node selection; any other URL (a user
    connection) is called directly.
    """
    model = str(request_state.get("judge_model_override") or "").strip()
    if not model:
        return {"model": judge_model, "endpoint": judge_endpoint or "", "_tier": 1} if judge_model else None
    url = str(request_state.get("judge_url_override") or "").strip()
    if not url:
        return {"model": model, "endpoint": "", "_tier": 1}
    for server in servers or ():
        if server.get("name") and _base_url(server.get("url") or "") == _base_url(url):
            return {"model": model, "endpoint": server["name"], "_tier": 1}
    token = str(request_state.get("judge_token_override") or "").strip() or "ollama"
    return {
        "model": model,
        "endpoint": "judge",
        "_tier": 1,
        "_user_conn_url": url,
        "_user_conn_token": token,
        "_user_conn_api_type": "ollama" if accepts_ollama_options(url, token) else "openai",
    }


def _is_answer(result: Mapping[str, Any]) -> bool:
    text = str(result.get("res") or "")
    return bool(result.get("model_cat")) and bool(text.strip()) and not _is_expert_failure(text)


def trivial_judge_rescue_model(
    request_state: Mapping[str, Any],
    task_results: list,
    judge_cfg: Mapping[str, Any] | None,
) -> dict | None:
    """Return ``judge_cfg`` when it should answer a trivial task whose experts all failed.

    Only the planner-free trivial path qualifies: its prompt is context-free,
    so the request's judge can answer it like a general expert. Keys limited
    to their own connections are rescued only by a judge on such a connection.
    """
    if not judge_cfg or not judge_cfg.get("model"):
        return None
    moe_modes = (request_state.get("user_permissions") or {}).get("moe_mode") or ()
    if (
        not request_state.get("trivial_fast_path")
        or request_state.get("complexity_level") != "trivial"
        or ("moe-auto:user-conns-only" in moe_modes and not judge_cfg.get("_user_conn_url"))
        or not task_results
        or any(_is_answer(result) for result in task_results)
        or any(
            _expert_failure_model(str(result.get("res") or "")) == judge_cfg["model"]
            for result in task_results
        )
    ):
        return None
    return dict(judge_cfg)


def is_moe_auto_preflight_eligible(
    query: str,
    complexity: str,
    *,
    mode: str,
    has_history: bool,
    has_multimodal: bool,
    system_prompt: str,
    tools: Any = None,
    files: Any = None,
) -> bool:
    """Adapt an API request to the graph-level eligibility contract."""
    return is_trivial_fast_path_eligible(
        {
            "input": query,
            "mode": mode,
            "chat_history": ["present"] if has_history else [],
            "images": ["present"] if has_multimodal else [],
            "system_prompt": system_prompt,
            "tools": tools,
            "files": files,
        },
        complexity,
    )
