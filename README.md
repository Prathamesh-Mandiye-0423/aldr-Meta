
---
title: Automated Legal Document Review (ALDR)
emoji: ⚖️
colorFrom: indigo
colorTo: blue
sdk: docker
pinned: false
tags:
  - openenv
  - legal
  - compliance
  - nlp
  - document-review
---

# ⚖️ ALDR — Automated Legal Document Review

**OpenEnv Environment** | Version 1.0.0

An AI legal auditing environment where an agent reviews multi-clause contracts, identifies policy violations, and detects missing mandatory protections called **"Ghost Clauses"**.

---

## Overview

ALDR uses a **D-AST (Document Abstract Syntax Tree)** approach: contracts are parsed into addressable clause nodes, enabling O(1) state lookups and deterministic, reproducible grading. A **Sliding Window** mechanism forces the agent to scroll through documents, simulating real-world document review workflows.

### The Wildcard: Clause Lineage

Every clause includes a **Lineage** field showing its full edit history — who drafted it, who redlined it, and internal notes from lawyers. This adds genuine industry friction:

```
[Lineage History]
  • Drafted by (Vendor Legal, 2024-01-10)
  • Flagged by (Client Legal, 2024-02-01) | Note: Requested mutual indemnification — Vendor refused.
  • Retained by (Vendor Legal, 2024-02-15)
```

---

## Tasks

| ID | Name | Difficulty | Description |
|---|---|---|---|
| `date-compliance` | Retention Period Compliance | 🟢 Easy | Find clauses violating the 24-month data retention policy |
| `liability-audit` | Indemnity Asymmetry Detection | 🟡 Medium | Detect non-mutual indemnification and unfair liability caps |
| `ghost-clause-detection` | Missing DPA Ghost Clause | 🔴 Hard | Find all violations AND detect that the Data Processing Addendum (DPA) is entirely absent |

---

## API Reference

### `POST /reset`
Start a new auditing episode.
```json
{ "task_id": "ghost-clause-detection" }
```

### `POST /step`
Execute one action. Returns an Observation with the next window of clauses.
```json
{ "action_type": "Scroll", "direction": "forward" }
{ "action_type": "FlagRisk", "clause_id": 4, "reason": "Indemnification is unilateral.", "rule_id": "LIAB-001" }
{ "action_type": "FlagMissing", "clause_type": "DPA", "reason": "Contract processes personal data but has no DPA." }
{ "action_type": "SubmitAudit", "summary": "Review complete. 3 violations found, DPA missing." }
```

### `GET /state`
JSON snapshot of all flags raised and current progress.

### `GET /grade`
Full grading breakdown after SubmitAudit (Precision, Recall, F1, Ghost Clause status).

### `GET /tasks`
List all available tasks.

---

## Grading

Agents are scored using **Precision / Recall / F1**:

| Event | Reward |
|---|---|
| Correct flag (True Positive) | +0.20 |
| False alarm (False Positive) | −0.10 |
| Ghost Clause detected | +0.40 |
| Audit submitted | +0.10 |

**F1 ≥ 0.5** = Success.

---

## Observation Space

Each step returns:

```json
{
  "window_text": "--- CLAUSE 4: Indemnification --- ...",
  "clause_ptr": 4,
  "total_clauses": 11,
  "firm_guidelines": "FIRM POLICY — ...",
  "task_description": "...",
  "active_flags": [...],
  "window_lineage": [[{"action": "Drafted by", "party": "Vendor Legal", ...}]],
  "current_step": 7,
  "max_steps": 50,
  "reward": 0.2,
  "cumulative_reward": 0.4,
  "done": false,
  "message": "Risk flagged on Clause 4. Recorded."
}
```

---

## Running Locally

```bash
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000

# Validate
bash validate-submission.sh

# Run inference agent
export MODEL_NAME=claude-sonnet-4-20250514
export ANTHROPIC_API_KEY=your_key
export TASK_ID=ghost-clause-detection
python inference.py
```

## Docker

```bash
docker build -t aldr-openenv .
docker run -p 8000:8000 aldr-openenv
```

---

## Architecture

```
openenv.yaml          # Task definitions & environment config
server.py             # FastAPI server (/reset /step /state /grade)
inference.py          # Agent loop with [START]/[STEP]/[END] STDOUT protocol
src/
  models.py           # Pydantic: Action, Observation, AuditState, GradeResult
  document_engine.py  # D-AST: Clause nodes + Sliding Window
  environment.py      # State machine: reset() step() state()
  grader.py           # F1 scoring: Precision / Recall / Ghost Clause detection
contracts/            # JSON contracts (Easy / Medium / Hard)
policies/             # Firm policy rules (ground truth)
```