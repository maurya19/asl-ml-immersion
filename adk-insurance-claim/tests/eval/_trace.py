"""Shared helpers for the claim eval metrics: read one agent trace.

Each metric file imports this module (agents-cli puts the metric file's
directory on sys.path). An eval case's expected behaviour is a JSON object in
its ``reference`` text; see build_dataset.py for the fields.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

CONFIRMATION_CALL = "adk_request_confirmation"


def expectation(instance: Dict[str, Any]) -> Dict[str, Any]:
    """Return the case's expected behaviour from its reference text."""
    ref = instance.get("reference") or {}
    if isinstance(ref, dict):
        ref = ref.get("response", ref)
        parts = ref.get("parts") or []
        text = "".join(p.get("text") or "" for p in parts)
    else:
        text = str(ref)
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {}


def events(instance: Dict[str, Any]) -> List[Dict[str, Any]]:
    agent_data = instance.get("agent_data") or {}
    return [e for t in agent_data.get("turns") or [] for e in t.get("events") or []]


def tool_calls(instance: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """(name, args) for every function call, in order."""
    calls = []
    for e in events(instance):
        for p in (e.get("content") or {}).get("parts") or []:
            fc = p.get("function_call")
            if fc:
                calls.append((fc.get("name"), fc.get("args") or {}))
    return calls


def tool_responses(instance: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """(name, response) for every function response, in order."""
    responses = []
    for e in events(instance):
        for p in (e.get("content") or {}).get("parts") or []:
            fr = p.get("function_response")
            if fr:
                responses.append((fr.get("name"), fr.get("response")))
    return responses


def final_decision(instance: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The decision recorded by the last successful finalize_decision."""
    decision = None
    for name, resp in tool_responses(instance):
        if name == "finalize_decision" and isinstance(resp, dict) and "decision" in resp:
            decision = resp["decision"]
    return decision


def last_payout(instance: Dict[str, Any]) -> Dict[str, Any]:
    payout: Dict[str, Any] = {}
    for name, resp in tool_responses(instance):
        if name == "estimate_payout" and isinstance(resp, dict) and "error" not in resp:
            payout = resp
    return payout


def outcome(instance: Dict[str, Any]) -> str:
    """Classify how the run ended.

    approved / rejected / requires_review: finalize_decision succeeded.
    pending_approval: an approval is waiting for human confirmation.
    needs_info: the agent stopped to ask for missing or invalid claim fields.
    none: none of the above.
    """
    decision = final_decision(instance)
    if decision:
        return decision.get("status", "none")
    for name, args in tool_calls(instance):
        if name == CONFIRMATION_CALL:
            original = args.get("originalFunctionCall") or {}
            if (original.get("args") or {}).get("status") == "approved":
                return "pending_approval"
    names = [n for n, _ in tool_calls(instance)]
    if "adk_request_input" in names:
        return "needs_info"
    for name, resp in reversed(tool_responses(instance)):
        if name == "ingest_claim":
            if isinstance(resp, dict) and resp.get("status") in ("incomplete", "invalid"):
                return "needs_info"
            break
    return "none"


def final_text(instance: Dict[str, Any]) -> str:
    resp = instance.get("response") or {}
    if isinstance(resp, dict):
        return "".join(p.get("text") or "" for p in resp.get("parts") or [])
    return str(resp or "")


_MONEY = re.compile(r"(?:\$|USD\s?)\s?([0-9][0-9,]*(?:\.[0-9]{1,2})?)|([0-9][0-9,]*\.[0-9]{2})\s?(?:USD|dollars)")


def money_figures(text: str) -> List[float]:
    """Dollar amounts written in the text ("$2,717.45", "2,717.45 USD")."""
    values = []
    for m in _MONEY.finditer(text):
        raw = (m.group(1) or m.group(2)).replace(",", "")
        try:
            values.append(float(raw))
        except ValueError:
            pass
    return values


def numbers_in(obj: Any) -> List[float]:
    """Every number that appears anywhere in a JSON-like value or string."""
    found: List[float] = []
    if isinstance(obj, bool):
        return found
    if isinstance(obj, (int, float)):
        found.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(numbers_in(v))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(numbers_in(v))
    elif isinstance(obj, str):
        for raw in re.findall(r"[0-9][0-9,]*(?:\.[0-9]+)?", obj):
            try:
                found.append(float(raw.replace(",", "")))
            except ValueError:
                pass
    return found
