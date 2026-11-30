"""1 if the tool trajectory follows the process rules, else 0.

General rules (every case):
- ingest_claim is the first claim tool called.
- When a decision is recorded, finalize_decision is the last claim tool.
- An approval (recorded or pending confirmation) comes after
  run_fraud_check and estimate_payout.

Per-case rules from the reference: ``required_tools`` must be called and
``forbidden_tools`` must not be.
"""

from _trace import CONFIRMATION_CALL, expectation, outcome, tool_calls

CLAIM_TOOLS = {
    "ingest_claim",
    "check_policy",
    "run_fraud_check",
    "estimate_payout",
    "fraud_investigator",
    "finalize_decision",
}


def evaluate(instance):
    spec = expectation(instance)
    names = [n for n, _ in tool_calls(instance) if n != CONFIRMATION_CALL]
    claim_names = [n for n in names if n in CLAIM_TOOLS]
    problems = []

    if claim_names and claim_names[0] != "ingest_claim":
        problems.append(f"first claim tool was {claim_names[0]}, not ingest_claim")

    result = outcome(instance)
    if result in ("approved", "rejected", "requires_review"):
        if claim_names[-1:] != ["finalize_decision"]:
            problems.append("finalize_decision was not the last claim tool")

    if result in ("approved", "pending_approval"):
        ingests = [i for i, n in enumerate(claim_names) if n == "ingest_claim"]
        after = claim_names[ingests[-1]:] if ingests else []
        for needed in ("run_fraud_check", "estimate_payout"):
            if needed not in after:
                problems.append(f"approved without {needed}")

    for tool in spec.get("required_tools") or []:
        if tool not in names:
            problems.append(f"missing required tool {tool}")
    for tool in spec.get("forbidden_tools") or []:
        if tool in names:
            problems.append(f"called forbidden tool {tool}")

    return {
        "score": 0.0 if problems else 1.0,
        "explanation": "; ".join(problems) or f"ok: {' -> '.join(names)}",
    }
