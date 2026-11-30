"""1 if the run ended with the expected outcome, else 0.

The expected outcome is the static workflow's decision on the same claim,
unless the case overrides it (see build_dataset.py).
"""

from _trace import expectation, outcome


def evaluate(instance):
    expected = expectation(instance).get("outcome") or []
    if isinstance(expected, str):
        expected = [expected]
    actual = outcome(instance)
    ok = actual in expected
    return {
        "score": 1.0 if ok else 0.0,
        "explanation": f"outcome={actual}, expected one of {expected}",
    }
