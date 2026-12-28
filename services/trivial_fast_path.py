"""Conservative eligibility gates for planner-free trivial requests.

The gate is shared by the API preflight and the graph planner so both layers
make the same decision.  It intentionally favours false negatives: bypassing
the planner is only safe for context-free, non-operational one-shot prompts.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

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
