insurance + Google ADK + multi-agent workflows

Use Case: Automated Claims Processing & Validation Assistant Business Problem Insurance claims processing involves multiple steps:

Collecting claim details (structured + unstructured docs)

Validating policy coverage

Checking for fraud

Estimating payout

Notifying customer

This is usually manual, slow, and error-prone.

# 🏥 Insurance Claims Processing with Google ADK

[![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/sinha4ravi/adk-insurance-lab)
[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open in GitHub](https://img.shields.io/badge/Open%20In-GitHub-black?logo=github)](https://github.com/sinha4ravi/adk-insurance-lab)

Automated Claims Processing & Validation Assistant built with Google's Agent Development Kit (ADK). This system streamlines the insurance claims process using AI-powered agents that handle each step of the workflow.

## Business Problem

Insurance claims processing traditionally involves multiple manual steps that are slow, costly, and prone to errors:

- Collecting claim details (structured + unstructured documents)
- Validating policy coverage
- Checking for potential fraud
- Estimating payouts
- Notifying customers

Our solution automates this entire workflow using specialized AI agents, reducing processing time from days to minutes while improving accuracy and consistency.

## 🚀 Key Benefits

<div style="display: flex; flex-wrap: wrap; gap: 20px; margin: 20px 0;">
    <div style="flex: 1; min-width: 300px; background: #f5f7fa; padding: 20px; border-radius: 8px;">
        <h3>⏱️ Faster Processing</h3>
        <p>Reduce claim processing time from days to minutes with automated workflows and AI-powered decision making.</p>
    </div>
    <div style="flex: 1; min-width: 300px; background: #f5f7fa; padding: 20px; border-radius: 8px;">
        <h3>🎯 Improved Accuracy</h3>
        <p>AI-powered validation reduces human error and ensures consistent claim evaluation.</p>
    </div>
    <div style="flex: 1; min-width: 300px; background: #f5f7fa; padding: 20px; border-radius: 8px;">
        <h3>💰 Cost Efficient</h3>
        <p>Lower operational costs through automation and reduced manual processing.</p>
    </div>
</div>

<div style="display: flex; flex-wrap: wrap; gap: 20px; margin: 20px 0;">
    <div style="flex: 1; min-width: 300px; background: #f5f7fa; padding: 20px; border-radius: 8px;">
        <h3>📈 Scalable</h3>
        <p>Easily handle varying claim volumes without additional resources.</p>
    </div>
    <div style="flex: 1; min-width: 300px; background: #f5f7fa; padding: 20px; border-radius: 8px;">
        <h3>📋 Audit Trail</h3>
        <p>Complete documentation of all processing steps for compliance and review.</p>
    </div>
    <div style="flex: 1; min-width: 300px; background: #f5f7fa; padding: 20px; border-radius: 8px;">
        <h3>🔌 Seamless Integration</h3>
        <p>Easily connects with existing policy management systems and data sources.</p>
    </div>
</div>

## 🏗️ Workflow Overview

Below is the complete claims processing workflow implemented by our system:

### Agent Responsibilities

1. **Data Ingestion Agent**
   - Processes both structured and unstructured claim documents
   - Extracts relevant information using AI/ML models
   - Normalizes data for downstream processing

2. **Policy Validation Agent**
   - Verifies claim against policy terms and conditions
   - Checks coverage limits and exclusions
   - Validates claim eligibility

3. **Fraud Check Agent**
   - Analyzes claim patterns for potential fraud
   - Cross-references with historical claims data
   - Flags suspicious claims for review

4. **Payout Estimator Agent**
   - Calculates estimated claim value
   - Considers policy limits and deductibles
   - Generates final settlement amount

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/sinha4ravi/adk-insurance-lab.git
   cd adk-insurance-lab
   ```
   
   Or use GitHub CLI:
   ```bash
   gh repo clone sinha4ravi/adk-insurance-lab
   cd adk-insurance-lab
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment variables:
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

## 🚀 Usage

### Running the Web Interface

```bash
adk web
```
Then open http://localhost:8000 in your browser.

### Programmatic Usage

```python
from insurance_agent import InsuranceClaimProcessor
import asyncio

async def process_claim():
    processor = InsuranceClaimProcessor()
    
    result = await processor.root_agent.tools[0]._run({
        "policy_number": "POL123456",
        "claim_amount": 5000,
        "incident_details": "Car accident on Main St",
        "supporting_documents": ["doc1.pdf", "photo1.jpg"]
    })
    
    print("Claim processing result:", result)

# Run the async function
asyncio.run(process_claim())
```

### Running the Steps as an MCP Server

Each workflow step is also available as an [MCP](https://modelcontextprotocol.io) tool:
`ingest_claim`, `validate_policy`, `check_fraud` and `estimate_payout`.

```bash
# Start the server (streamable HTTP on port 4200, override with PORT)
python -m insurance_agent.mcp_server

# In another terminal, make the claim workflow call the server's tools
export INSURANCE_MCP_URL=http://localhost:4200/mcp   # PowerShell: $env:INSURANCE_MCP_URL = "http://localhost:4200/mcp"
adk web
```

If `INSURANCE_MCP_URL` is unset, the workflow runs the same steps in-process.

The server also speaks MCP over STDIO, for a client that launches it as a child process:
`python -m insurance_agent.mcp_server --transport stdio` (or `MCP_TRANSPORT=stdio`). The
registry entry carries that command, and setting `INSURANCE_MCP_TRANSPORT=stdio` makes
`claim_intake_agent` launch the server itself, so only the A2A server needs starting. The
claim workflow's own MCP client (`INSURANCE_MCP_URL`) stays on HTTP.
Any other MCP client can connect to the same URL. The server has no
authentication, so add it before exposing the server beyond localhost.

### Running the Agent as an A2A Server

The claim processing agent can also be called by other agents over the
[A2A (Agent2Agent) protocol](https://a2a-protocol.org). A2A is agent to agent
(send a claim, get a decision); MCP is agent to tool. They combine: the A2A agent's
`process_claim` tool runs the workflow through the MCP server when `INSURANCE_MCP_URL` is set.

```bash
# Optional: start the MCP server first (see above) and set INSURANCE_MCP_URL

# Start the A2A server (port 8001, override with A2A_PORT; bind/advertised host with A2A_HOST)
python -m insurance_agent.a2a_server

# Agent card
curl http://localhost:8001/.well-known/agent-card.json
```

Send a claim from Python, or use `make_remote_claim_agent()` as a `sub_agent` of your own ADK agent:

```python
import asyncio
from insurance_agent.a2a_client import submit_claim

claim = {"claim_id": "CLAIM-1", "policy_number": "POL-123456", "claim_type": "auto",
         "incident_date": "2026-10-01", "claim_amount": 1873.45}
print(asyncio.run(submit_claim(claim, "http://localhost:8001")))
```

The server runs the root agent, which calls Gemini, so it needs Google credentials
(`insurance_agent/.env`; with Vertex AI run `gcloud auth application-default login`).
The A2A server has no authentication, so keep it on localhost until that is added.

### Discovering Agents and Collaborating (A2A + MCP)

Agents and tool servers are found by capability through the registry,
`insurance_agent/registry.json`, not by hard-coded URL. Each entry lists a `url` and its
`capabilities`; the `url_env` variable (`INSURANCE_A2A_URL`, `INSURANCE_MCP_URL`) overrides the
URL for a deployment, and `INSURANCE_REGISTRY` points at a different registry file.

```python
import asyncio
from insurance_agent import registry

card = asyncio.run(registry.discover_agent_card("claim_processing"))  # live A2A agent card
print(card["name"], [s["id"] for s in card["skills"]])
```

`claim_intake_agent` shows the two protocols working together. It looks up the MCP server
(`claim_ingestion`) and the A2A claim agent (`claim_processing`) in the registry. From the MCP server
it takes the tools `ingest_claim` and `validate_policy`, its instructions (the `claim_intake` MCP
prompt) and the `coverage_rules` MCP resource. It then sends the claim to the claim agent over A2A
(`submit_claim_for_processing`) and reports the outcome, including a claim that waits for an adjuster.

```bash
python -m insurance_agent.mcp_server      # terminal 1: MCP tools (port 4200)
python -m insurance_agent.a2a_server      # terminal 2: claim agent over A2A (port 8001)
adk web                                   # terminal 3: pick claim_intake_agent
```

Both agents call Gemini, so both need the Google credentials from `insurance_agent/.env`.

### Long-Running Claims (A2A task states, streaming, polling, push)

A claim the fraud check cannot decide (risk score between 0.4 and 0.7) needs a person. The claim
agent raises a long-running tool call, `request_adjuster_review`, so the A2A task pauses in the
`input-required` state instead of returning a decision. The adjuster's decision is sent as a
follow-up message on the same task, which resumes it. The server
(`insurance_agent/a2a_app.py`) builds the A2A app by hand around ADK's `A2aAgentExecutor`, because
ADK's `to_a2a` never sends push notifications. The task store is in memory: tasks are lost on restart.

The client helpers in `insurance_agent/a2a_client.py` cover each way of following a claim:

```python
import asyncio
from insurance_agent.a2a_client import (
    stream_claim, start_claim, wait_for_claim, get_claim_status, reply_to_claim)

# Streaming: SUBMITTED -> WORKING (progress) -> COMPLETED, or INPUT_REQUIRED if flagged
async for update in stream_claim(claim):
    print(update.state, update.text)

# Polling: returns at once; check later
started = await start_claim(claim)
final = await wait_for_claim(started.task_id)        # or get_claim_status(task_id)

# Push: the server POSTs every update to your webhook (token echoed in X-A2A-Notification-Token)
await start_claim(claim, webhook_url="https://example.com/hook", webhook_token="secret")

# A paused claim: send the adjuster's decision to resume the same task
if final.needs_input:
    done = await reply_to_claim(final.task_id, final.context_id, "Adjuster approved the claim.")
```

### MCP Resources and Prompts

Besides the four tools, the MCP server offers a resource, `claims://coverage-rules` (policy format,
covered types, payout limits, deductible, when a claim goes to an adjuster), and a prompt,
`claim_intake`, which is the intake agent's instructions. The coverage rules mirror the rules in the
claim steps; change both together. ADK attaches a loaded resource to the next LLM request only.

### Authentication

Both servers accept a bearer key. Set the keys on the server and the matching token on each client:

| Server | Server env var | Client env var |
|---|---|---|
| A2A claim agent | `A2A_API_KEYS` | `INSURANCE_A2A_TOKEN` |
| MCP server (HTTP) | `MCP_API_KEYS` | `INSURANCE_MCP_TOKEN` |

`*_API_KEYS` takes a comma-separated list, so a key can be rotated by adding the new one before
removing the old one. Requests without a valid key get `401`. The A2A agent card stays public for
discovery and declares the bearer requirement. The A2A server calls the MCP server, so give it
`INSURANCE_MCP_TOKEN` too. With no keys set a server is open and logs a warning. STDIO MCP has no
key: the client launched the server process itself.

```bash
MCP_API_KEYS=mcp-key python -m insurance_agent.mcp_server
A2A_API_KEYS=a2a-key INSURANCE_MCP_URL=http://localhost:4200/mcp INSURANCE_MCP_TOKEN=mcp-key \
    python -m insurance_agent.a2a_server
INSURANCE_A2A_TOKEN=a2a-key INSURANCE_MCP_TOKEN=mcp-key adk web
```

### Running the Tests

Run these from the `adk-insurance-claim` directory with the virtual environment active
(`pip install -r requirements.txt` first). No server needs to be running.

```bash
# MCP server tests: tools, resource, prompt, STDIO transport, step chaining, and an end-to-end check that the
# workflow gives the same result through MCP as in-process
python -m pytest test_mcp_server.py -v

# A2A server and client tests: agent card, and a claim sent over A2A to a
# stand-in agent (no Google credentials needed)
python -m pytest test_a2a_server.py -v

# Registry lookup, live agent-card discovery, and the intake agent calling an MCP
# server and an A2A agent together (scripted LLM, no Google credentials needed)
python -m pytest test_discovery_collaboration.py -v

# Long-running claims over A2A: streaming, polling, push to a webhook, and an
# input-required claim resumed by an adjuster's reply (stand-in agent, no credentials)
python -m pytest test_long_running.py -v

# Authentication: 401 without a key, key rotation, public agent card, and the
# intake flow against secured A2A and MCP servers (no credentials needed)
python -m pytest test_auth.py -v

# Fraud detection scripts (print their results; exit code 0 means they ran)
python test_fraud_detection.py
python test_fraud_detection_enhanced.py
python test_fraud_agent_directly.py
```

`test_mcp_server.py` starts its own server on a free port, so it won't clash with
one you already have running on port 4200.

## 📚 Documentation

For detailed documentation, please see:

- [Architecture Overview](docs/architecture.md) - High-level system design and components
- [Fraud Detection System](docs/fraud_detection_architecture.md) - Detailed fraud detection workflow and components
- [API Reference](docs/api.md) - API endpoints and usage examples
- [Development Guide](docs/development.md) - Local setup and contribution guidelines
- [Deployment Guide](docs/deployment.md) - Production deployment instructions

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Google ADK Team for the Agent Development Kit
- All contributors who have helped improve this project

---

<div align="center">
  Made with ❤️ by Your Name
</div>

## Features



## 🏗️ System Architecture

The system follows a modular, agent-based architecture designed for scalability and maintainability. Below is a high-level overview of the architecture:

```mermaid
graph TD
    A[Claim Submission] --> B[Data Ingestion Agent]
    B --> C[Policy Validation Agent]
    C --> D[Fraud Detection Engine]
    D --> E[Risk Assessment]
    E --> F[Decision Engine]
    F --> G{Approval?}
    G -->|Yes| H[Payout Estimation]
    G -->|No| I[Manual Review]
    
    subgraph "Fraud Detection Engine"
    D --> D1[Claim Amount Analysis]
    D --> D2[Incident Details Analysis]
    D --> D3[Claim Timing Analysis]
    D --> D4[Vehicle Value Assessment]
    D --> D5[Previous Claims Check]
    end
```

### Core Components

1. **Data Ingestion Agent**
   - Validates and normalizes incoming claim data
   - Processes both structured and unstructured documents
   - Enriches data with additional context

2. **Policy Validation Agent**
   - Verifies policy details and coverage
   - Checks policy status and effective dates
   - Validates claim against policy terms

3. **Fraud Detection Engine**
   - Comprehensive fraud detection with multiple analysis modules
   - Real-time risk scoring and fraud indicators
   - Detailed documentation available in [Fraud Detection Architecture](docs/fraud_detection_architecture.md)

4. **Payout Estimator Agent**
   - Calculates the approved payout amount
   - Considers policy limits and deductibles
   - Generates final settlement proposal

5. **Coordinator Agent**
   - Manages the workflow between all agents
   - Handles error recovery and retries
   - Maintains audit trail of all processing steps

For a detailed view of the fraud detection architecture, see the [Fraud Detection System Documentation](docs/fraud_detection_architecture.md).

## 🤝 Contributing

We welcome contributions! Please see our [Contribution Guidelines](CONTRIBUTING.md) for details on how to get started.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

🔹 How Google ADK fits Sequential Workflow (Step-by-Step Claims Flow)

Agent A (Data Ingestion Agent): Reads claim form, extracts key info (policy number, damage description).

Agent B (Policy Validation Agent): Checks coverage rules (does policy cover this type of claim?).

Agent C (Fraud Check Agent): Flags suspicious patterns (duplicate claims, unusual claim sizes).

Agent D (Payout Estimator): Suggests a settlement amount based on claim type + history.

Each runs sequentially, passing output to the next step.

Parallel Workflow (Faster Validation)

Policy Validation Agent and Fraud Check Agent can run in parallel because they don’t depend on each other.

This cuts processing time (important for scaling).

Multi-Agent Workflow (Specialized Collaboration)

A Coordinator Agent (like an ADK “router”) decides which specialized agents to trigger:

Simple claims? → Skip Fraud Check, just Policy Validation + Payout.

Complex/high-value claims? → Run all agents including Fraud + Extra Audit Agent.

This shows ADK’s ability to route dynamically and avoid wasted compute.

🔹 Why This is a Good POC Simple enough to demo quickly (small dataset, mock rules).

Relatable business value → faster, more accurate claims processing.

Highlights ADK strengths:

Sequential workflows (A → B → C → D).

Parallel workflows (fraud + validation).

Multi-agent collaboration (different “experts” working together).