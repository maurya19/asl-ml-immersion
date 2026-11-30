"""1 if every dollar amount in the final reply came from the user or a tool.

Catches the coordinator inventing or recomputing money figures. A figure is
grounded if it appears in the user's messages or in any tool response. A
$0.00 payout is also grounded when the claim was not approved (rejected or
escalated claims pay nothing).
"""

from _trace import (
    events,
    final_text,
    money_figures,
    numbers_in,
    outcome,
    tool_responses,
)


def evaluate(instance):
    figures = money_figures(final_text(instance))
    if not figures:
        return {"score": 1.0, "explanation": "no dollar amounts in the reply"}

    known = set()
    if outcome(instance) not in ("approved", "pending_approval"):
        known.add(0.0)
    for _, resp in tool_responses(instance):
        known.update(round(n, 2) for n in numbers_in(resp))
    for e in events(instance):
        if e.get("author") == "user":
            for p in (e.get("content") or {}).get("parts") or []:
                known.update(round(n, 2) for n in numbers_in(p.get("text") or ""))
    prompt = instance.get("prompt") or {}
    for p in prompt.get("parts") or []:
        known.update(round(n, 2) for n in numbers_in(p.get("text") or ""))

    ungrounded = [f for f in figures if round(f, 2) not in known]
    return {
        "score": 0.0 if ungrounded else 1.0,
        "explanation": (
            f"ungrounded amounts: {ungrounded}" if ungrounded else f"all grounded: {figures}"
        ),
    }
