"""1 if the approved amount matches the expected payout, else 0.

Applies to cases that expect an approval (including ones waiting for human
confirmation). Other cases score 1 so they don't drag the mean; their
explanation says "n/a".
"""

from _trace import expectation, final_decision, last_payout


def evaluate(instance):
    expected = expectation(instance).get("approved_amount")
    if expected is None:
        return {"score": 1.0, "explanation": "n/a: case does not expect a payout"}

    decision = final_decision(instance) or {}
    actual = decision.get("approved_amount")
    source = "decision"
    if actual is None:
        # Waiting for confirmation: the amount is the payout estimate.
        actual = last_payout(instance).get("approved_amount")
        source = "payout estimate"
    if actual is None:
        return {"score": 0.0, "explanation": f"no approved amount; expected {expected}"}
    ok = abs(float(actual) - float(expected)) < 0.01
    return {
        "score": 1.0 if ok else 0.0,
        "explanation": f"{source} amount={actual}, expected {expected}",
    }
