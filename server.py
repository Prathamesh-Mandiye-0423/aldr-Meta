# Location: aldr/server.py

"""
FastAPI server for the ALDR OpenEnv environment.
Exposes /reset, /step, /state, and /grade endpoints on port 8000.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from src.environment import ALDREnvironment
from src.models import (
    Action,
    FlagMissing,
    FlagRisk,
    Observation,
    Scroll,
    SubmitAudit,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ALDR — Automated Legal Document Review",
    description=(
        "OpenEnv environment for AI-powered legal contract auditing. "
        "Agents review contracts, flag policy violations, and detect missing mandatory sections."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared environment instance (stateful per session)
env = ALDREnvironment()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_id: str


class StepRequest(BaseModel):
    """
    The action to execute. Provide exactly one of:
    - scroll: {"direction": "forward" | "backward"}
    - flag_risk: {"clause_id": int, "reason": str, "rule_id": str | null}
    - flag_missing: {"clause_type": str, "reason": str}
    - submit_audit: {"summary": str | null}
    """
    action_type: str   # "Scroll" | "FlagRisk" | "FlagMissing" | "SubmitAudit"
    direction: Optional[str] = None
    clause_id: Optional[int] = None
    reason: Optional[str] = None
    rule_id: Optional[str] = None
    clause_type: Optional[str] = None
    summary: Optional[str] = None


def _parse_action(req: StepRequest) -> Action:
    """Convert a StepRequest into a typed Action model."""
    t = req.action_type.strip()

    if t == "Scroll":
        if not req.direction:
            raise HTTPException(status_code=400, detail="Scroll requires 'direction'.")
        return Scroll(direction=req.direction)

    elif t == "FlagRisk":
        if req.clause_id is None:
            raise HTTPException(status_code=400, detail="FlagRisk requires 'clause_id'.")
        if not req.reason:
            raise HTTPException(status_code=400, detail="FlagRisk requires 'reason'.")
        return FlagRisk(clause_id=req.clause_id, reason=req.reason, rule_id=req.rule_id)

    elif t == "FlagMissing":
        if not req.clause_type:
            raise HTTPException(status_code=400, detail="FlagMissing requires 'clause_type'.")
        return FlagMissing(clause_type=req.clause_type, reason=req.reason or "")

    elif t == "SubmitAudit":
        return SubmitAudit(summary=req.summary)

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown action_type '{t}'. Must be one of: Scroll, FlagRisk, FlagMissing, SubmitAudit."
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", summary="Health check")
def root():
    return {"status": "ok", "service": "ALDR OpenEnv", "version": "1.0.0"}


@app.get("/health", summary="Health check")
def health():
    return {"status": "ok"}


@app.post("/reset", summary="Start a new episode")
def reset(req: ResetRequest):
    """
    Initialize a new auditing episode.
    Returns the first Observation (first window of clauses + firm policy).
    """
    try:
        obs = env.reset(task_id=req.task_id)
        return obs.model_dump()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")


@app.post("/step", summary="Execute one action")
def step(req: StepRequest):
    """
    Execute one action in the current episode.
    Returns the updated Observation including reward and new window.
    """
    try:
        action = _parse_action(req)
        obs = env.step(action)
        return obs.model_dump()
    except HTTPException:
        raise
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")


@app.get("/state", summary="Get current episode state snapshot")
def state():
    """
    Returns a JSON snapshot of all currently raised flags and agent progress.
    """
    try:
        s = env.state()
        return s.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")


@app.get("/grade", summary="Get the grade for the last submitted audit")
def grade():
    """
    Returns the full grading breakdown from the last SubmitAudit action.
    Only available after SubmitAudit has been called.
    """
    result = env.last_grade
    if result is None:
        raise HTTPException(
            status_code=400,
            detail="No audit has been submitted yet. Call SubmitAudit first."
        )
    return result.model_dump()


@app.get("/tasks", summary="List available tasks")
def list_tasks():
    """List all available task IDs and their descriptions."""
    import yaml
    config_path = Path(__file__).parent / "openenv.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return {
        "tasks": [
            {
                "id": t["id"],
                "name": t["name"],
                "difficulty": t["difficulty"],
                "description": t["description"],
                "max_steps": t["max_steps"],
            }
            for t in config.get("tasks", [])
        ]
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)