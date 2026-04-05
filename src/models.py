# Location: aldr/src/models.py

"""
Pydantic data models for the ALDR OpenEnv environment.
Defines all Action types, Observation schema, and Reward structures.
"""

from __future__ import annotations
from typing import Any, List, Literal, Optional, Union
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Action Models
# ---------------------------------------------------------------------------

class Scroll(BaseModel):
    """Move the clause pointer forward or backward through the document."""
    action_type: Literal["Scroll"] = "Scroll"
    direction: Literal["forward", "backward"] = Field(
        ...,
        description="Direction to scroll: 'forward' (next clauses) or 'backward' (previous clauses)."
    )


class FlagRisk(BaseModel):
    """Flag a specific clause as containing a policy risk."""
    action_type: Literal["FlagRisk"] = "FlagRisk"
    clause_id: int = Field(
        ...,
        description="The ID of the clause being flagged.",
        ge=0
    )
    reason: str = Field(
        ...,
        description="Human-readable explanation of the identified risk.",
        min_length=10,
        max_length=500
    )
    rule_id: Optional[str] = Field(
        default=None,
        description="Optional: The specific firm policy rule ID being violated (e.g. 'RET-001')."
    )


class FlagMissing(BaseModel):
    """Flag a mandatory section that is entirely absent from the contract."""
    action_type: Literal["FlagMissing"] = "FlagMissing"
    clause_type: str = Field(
        ...,
        description="The type of mandatory section that is missing (e.g. 'DPA', 'GDPR_COMPLIANCE').",
        min_length=2,
        max_length=100
    )
    reason: str = Field(
        default="",
        description="Optional explanation of why this section is required.",
        max_length=500
    )


class SubmitAudit(BaseModel):
    """Signal that the agent has completed its review and is submitting the final audit report."""
    action_type: Literal["SubmitAudit"] = "SubmitAudit"
    summary: Optional[str] = Field(
        default=None,
        description="Optional brief summary of the audit findings.",
        max_length=1000
    )


# Union of all valid actions
Action = Union[Scroll, FlagRisk, FlagMissing, SubmitAudit]


# ---------------------------------------------------------------------------
# Observation Model
# ---------------------------------------------------------------------------

class LineageEntry(BaseModel):
    """A single entry in a clause's edit history."""
    action: str
    party: str
    date: str
    note: Optional[str] = None


class ActiveFlag(BaseModel):
    """A flag currently raised by the agent."""
    flag_type: Literal["risk", "missing"]
    clause_id: Optional[int] = None          # For FlagRisk
    clause_type: Optional[str] = None        # For FlagMissing
    reason: str
    rule_id: Optional[str] = None
    step_raised: int


class Observation(BaseModel):
    """
    The observation returned after each step.
    Represents what the agent can 'see' at the current document position.
    """
    # Current window of clauses (D-AST Sliding Window)
    window_text: str = Field(
        ...,
        description="Formatted text of the current clause window, including clause IDs and titles."
    )
    clause_ptr: int = Field(
        ...,
        description="Index of the first clause in the current window.",
        ge=0
    )
    total_clauses: int = Field(
        ...,
        description="Total number of clauses in the contract.",
        gt=0
    )

    # Context provided to the agent
    firm_guidelines: str = Field(
        ...,
        description="A summary of the firm's compliance policy rules relevant to this task."
    )
    task_description: str = Field(
        ...,
        description="Description of the current audit task."
    )

    # Agent state
    active_flags: List[ActiveFlag] = Field(
        default_factory=list,
        description="All flags the agent has raised so far in this episode."
    )
    current_step: int = Field(
        ...,
        description="The current step number.",
        ge=0
    )
    max_steps: int = Field(
        ...,
        description="Maximum number of steps allowed for this task."
    )

    # Lineage (the "Wildcard" — shows clause history to the agent)
    window_lineage: List[List[LineageEntry]] = Field(
        default_factory=list,
        description="Edit history for each clause in the current window. Adds real-world friction."
    )

    # Terminal state
    done: bool = Field(
        default=False,
        description="Whether the episode has ended."
    )
    reward: float = Field(
        default=0.0,
        description="Reward received for the last action."
    )
    cumulative_reward: float = Field(
        default=0.0,
        description="Total accumulated reward for this episode."
    )
    message: Optional[str] = Field(
        default=None,
        description="Optional message from the environment (e.g. error or confirmation)."
    )


# ---------------------------------------------------------------------------
# State Snapshot (returned by /state endpoint)
# ---------------------------------------------------------------------------

class AuditState(BaseModel):
    """Full state snapshot of the current audit session."""
    task_id: str
    contract_id: str
    contract_title: str
    clause_ptr: int
    total_clauses: int
    current_step: int
    max_steps: int
    active_flags: List[ActiveFlag]
    cumulative_reward: float
    done: bool
    episode_id: str


# ---------------------------------------------------------------------------
# Grader Models
# ---------------------------------------------------------------------------

class GroundTruthFlag(BaseModel):
    """A single ground truth violation entry."""
    clause_id: Optional[int] = None
    section_type: Optional[str] = None     # For missing sections
    rule_id: str
    reason: str


class GradeResult(BaseModel):
    """The result of grading an agent's audit submission."""
    task_id: str
    episode_id: str
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    ghost_clause_caught: bool
    total_reward: float
    steps_taken: int
    success: bool
    breakdown: List[dict]