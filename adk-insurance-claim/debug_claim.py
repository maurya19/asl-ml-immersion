"""Run one sample claim through the workflow without calling Gemini.

Open this file in VS Code, set breakpoints in insurance_agent/workflow.py, then
press F5 and choose "Python Debugger: Current File".
"""

import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from insurance_agent import process_claim  # noqa: E402

CLAIM = {
    "policy_number": "POL-123456",
    "claim_type": "auto",
    "incident_date": "2026-10-01",
    "claim_amount": 5000,
    "incident_details": "Car accident on Main St",
}


if __name__ == "__main__":
    result = asyncio.run(process_claim(CLAIM))
    print(result)
