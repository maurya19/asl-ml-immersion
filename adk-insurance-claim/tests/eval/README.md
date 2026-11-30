# Claim coordinator eval

Checks the LLM claims coordinator (`insurance_agent/agent.py`) against the
deterministic graph workflow (`insurance_agent/workflow.py`) and the process
rules. All metrics are local Python checks on the trace: no judge model and
no Eval Service.

| Metric | Passes when |
|---|---|
| `decision_accuracy` | the run ends with the expected outcome |
| `payout_accuracy` | the approved amount equals the expected payout |
| `trajectory_compliance` | ingest first, finalize last, fraud check and payout before any approval, plus each case's required/forbidden tools |
| `amounts_grounded` | every $ figure in the reply came from the user or a tool |

Thresholds are in `eval_config.yaml`.

## Datasets

`build_dataset.py` is the source of truth. It runs each case's structured
claim through the static workflow to get the expected outcome and payout. A
few cases override that outcome where the coordinator is meant to differ, such
as asking for missing fields instead of rejecting. Each override records its
reason in the case's `reference`.

- `datasets/claims.json`: dev cases. Iterate on these.
- `datasets/holdout.json`: grade only when you think you're done.

Rebuild after changing cases or business rules:

    .venv/bin/python tests/eval/build_dataset.py

## Run

From `adk-insurance-claim/`, start the agent, then run the eval against it:

    .venv/bin/adk api_server --port 8765 .
    agents-cli eval run --url http://localhost:8765 \
        --dataset tests/eval/datasets/claims.json \
        --config tests/eval/eval_config.yaml

Results go to `artifacts/grade_results/` (git-ignored). Compare two runs with
`agents-cli eval compare <old>.json <new>.json`.

`agents-cli-manifest.yaml` exists only so agents-cli can find the agent. This
project was not scaffolded with agents-cli.
