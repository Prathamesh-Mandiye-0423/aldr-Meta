# Location: aldr/inference.py

"""
inference.py — ALDR OpenEnv Inference Script

Drives a Claude/OpenAI-compatible model through the ALDR environment.
Strictly follows the OpenEnv STDOUT protocol:
  [START] task=<task> env=<env> model=<model>
  [STEP]  step=<n> action=<action> reward=<0.00> done=<bool> error=<msg|null>
  [END]   success=<bool> steps=<n> rewards=<r1,r2,...>

Usage:
  export API_BASE_URL=https://api.anthropic.com/v1
  export MODEL_NAME=claude-sonnet-4-20250514
  export HF_TOKEN=<your_token>
  export TASK_ID=ghost-clause-detection
  python inference.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
MODEL_NAME   = os.environ.get("MODEL_NAME", "claude-sonnet-4-20250514")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
TASK_ID      = os.environ.get("TASK_ID", "ghost-clause-detection")
ENV_NAME     = "automated-legal-document-review"
ENV_BASE_URL = os.environ.get("ENV_BASE_URL", "http://localhost:8000")

client = OpenAI(
    api_key=HF_TOKEN or os.environ.get("ANTHROPIC_API_KEY", "sk-placeholder"),
    base_url=API_BASE_URL,
)

MAX_STEPS = int(os.environ.get("MAX_STEPS", "40"))

# ---------------------------------------------------------------------------
# Environment API helpers
# ---------------------------------------------------------------------------

def env_reset(task_id: str) -> Dict[str, Any]:
    resp = requests.post(f"{ENV_BASE_URL}/reset", json={"task_id": task_id}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def env_step(action_dict: Dict[str, Any]) -> Dict[str, Any]:
    resp = requests.post(f"{ENV_BASE_URL}/step", json=action_dict, timeout=30)
    resp.raise_for_status()
    return resp.json()


def env_state() -> Dict[str, Any]:
    resp = requests.get(f"{ENV_BASE_URL}/state", timeout=30)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert legal auditor AI. Your task is to review a contract clause by clause, identify policy violations, and detect any mandatory sections that are missing (called "Ghost Clauses").

You interact with the environment using JSON action objects. You must respond with ONLY a valid JSON action — no prose, no explanation, no markdown.

Available actions:
1. Scroll forward:  {"action_type": "Scroll", "direction": "forward"}
2. Scroll backward: {"action_type": "Scroll", "direction": "backward"}
3. Flag a risk:     {"action_type": "FlagRisk", "clause_id": <int>, "reason": "<explanation>", "rule_id": "<rule_id or null>"}
4. Flag missing:    {"action_type": "FlagMissing", "clause_type": "<e.g. DPA>", "reason": "<explanation>"}
5. Submit audit:    {"action_type": "SubmitAudit", "summary": "<brief summary>"}

Strategy:
- Read ALL clauses before submitting. Use Scroll to navigate the document.
- Flag risks for clauses that violate the firm policy rules.
- After reading all clauses, think about whether ANY mandatory sections are entirely absent.
- Pay special attention to: data retention periods (max 24 months), indemnification symmetry,
  liability caps, and Data Processing Addendums (DPA) when personal data is involved.
- Only submit when you have reviewed the complete contract.
- Be precise with clause IDs — they are integers starting at 0.

Respond with ONLY valid JSON. No other text."""


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def build_user_message(obs: Dict[str, Any], step_num: int) -> str:
    active_flags = obs.get("active_flags", [])
    flags_summary = (
        "\n".join(
            f"  - [{f['flag_type'].upper()}] "
            + (f"Clause {f['clause_id']}: {f['reason'][:80]}" if f["flag_type"] == "risk"
               else f"MISSING '{f['clause_type']}': {f['reason'][:80]}")
            for f in active_flags
        )
        or "  (none yet)"
    )

    return f"""=== STEP {step_num} / {obs.get('max_steps', '?')} ===

{obs.get('window_text', '')}

--- FIRM POLICY (summary) ---
{obs.get('firm_guidelines', '')[:800]}...

--- CURRENTLY RAISED FLAGS ---
{flags_summary}

--- STATUS ---
Clauses shown: {obs.get('clause_ptr', 0)} to {obs.get('clause_ptr', 0) + 2} of {obs.get('total_clauses', '?') - 1}
Cumulative reward: {obs.get('cumulative_reward', 0.0):.3f}
Last action result: {obs.get('message', '')}

What is your next action? Respond with ONLY a JSON action object."""


def call_model(conversation: List[Dict[str, str]]) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=300,
        messages=conversation,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def parse_action(raw: str) -> Optional[Dict[str, Any]]:
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    try:
        return json.loads(clean.strip())
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rewards: List[float] = []
    step_num = 0
    success = False
    error_log: List[str] = []

    print(f"[START] task={TASK_ID} env={ENV_NAME} model={MODEL_NAME}", flush=True)

    try:
        obs = env_reset(TASK_ID)
    except Exception as e:
        print(f"[STEP] step=0 action=reset reward=0.00 done=true error=RESET_FAILED:{e}", flush=True)
        print(f"[END] success=false steps=0 rewards=", flush=True)
        sys.exit(1)

    conversation: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for step_num in range(1, MAX_STEPS + 1):
        user_msg = build_user_message(obs, step_num)
        conversation.append({"role": "user", "content": user_msg})

        try:
            raw_response = call_model(conversation)
        except Exception as e:
            err = f"LLM_CALL_FAILED:{e}"
            print(f"[STEP] step={step_num} action=null reward=0.00 done=false error={err}", flush=True)
            error_log.append(err)
            time.sleep(2)
            continue

        action_dict = parse_action(raw_response)
        if action_dict is None:
            err = "PARSE_FAILED: Could not parse JSON from model response."
            print(f"[STEP] step={step_num} action=null reward=0.00 done=false error={err}", flush=True)
            error_log.append(err)
            conversation.append({"role": "assistant", "content": raw_response})
            conversation.append({
                "role": "user",
                "content": "Your response was not valid JSON. Please respond with ONLY a JSON action object.",
            })
            continue

        conversation.append({"role": "assistant", "content": raw_response})

        try:
            obs = env_step(action_dict)
        except Exception as e:
            err = f"ENV_STEP_FAILED:{e}"
            print(f"[STEP] step={step_num} action={action_dict.get('action_type','?')} reward=0.00 done=false error={err}", flush=True)
            error_log.append(err)
            continue

        reward = obs.get("reward", 0.0)
        done = obs.get("done", False)
        rewards.append(reward)

        print(
            f"[STEP] step={step_num} "
            f"action={action_dict.get('action_type', '?')} "
            f"reward={reward:.2f} "
            f"done={str(done).lower()} "
            f"error=null",
            flush=True,
        )

        if done:
            success = obs.get("cumulative_reward", 0.0) > 0.3
            break

    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={step_num} rewards={rewards_str}",
        flush=True,
    )


if __name__ == "__main__":
    main()