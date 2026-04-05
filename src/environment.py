# Location: aldr/src/environment.py

"""
ALDR Environment: The core OpenEnv state machine.

Implements reset(), step(), and state() following the OpenEnv protocol.
Manages episode lifecycle, reward accumulation, and observation generation.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.document_engine import DocumentEngine
from src.grader import Grader
from src.models import (
    Action,
    ActiveFlag,
    AuditState,
    FlagMissing,
    FlagRisk,
    GradeResult,
    Observation,
    Scroll,
    SubmitAudit,
)

BASE_DIR = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Policy formatter
# ---------------------------------------------------------------------------

def _format_policy_for_agent(policy: dict) -> str:
    lines = [f"FIRM POLICY — {policy.get('policy_name', '')} v{policy.get('policy_version', '')}"]
    lines.append("=" * 60)
    for rule in policy.get("rules", []):
        lines.append(
            f"[{rule['rule_id']}] ({rule['severity']}) {rule['description']}"
        )
    lines.append("")
    lines.append("MANDATORY SECTIONS (must be present in applicable contracts):")
    for section in policy.get("mandatory_sections", []):
        lines.append(
            f"  • {section['full_name']} ({section['section_type']}) — "
            f"Required when: {section['required_when']}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ALDR Environment
# ---------------------------------------------------------------------------

class ALDREnvironment:
    """
    Automated Legal Document Review (ALDR) OpenEnv Environment.

    State machine that manages contract auditing episodes.
    Supports three tasks of increasing difficulty.
    """

    def __init__(self, config_path: Optional[Path] = None):
        if config_path is None:
            config_path = BASE_DIR / "openenv.yaml"

        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

        env_cfg = self._config.get("environment", {})
        self._window_size: int = env_cfg.get("window_size", 3)
        self._false_positive_penalty: float = env_cfg.get("false_positive_penalty", 0.1)
        self._correct_flag_reward: float = env_cfg.get("correct_flag_reward", 0.2)
        self._ghost_clause_reward: float = env_cfg.get("ghost_clause_reward", 0.4)
        self._submission_bonus: float = env_cfg.get("submission_bonus", 0.1)

        self._task_configs: Dict[str, dict] = {
            t["id"]: t for t in self._config.get("tasks", [])
        }

        policy_path = BASE_DIR / "policies" / "firm_policy.json"
        with open(policy_path, "r") as f:
            self._firm_policy = json.load(f)
        self._policy_text = _format_policy_for_agent(self._firm_policy)

        self._engine = DocumentEngine(window_size=self._window_size)
        self._grader = Grader(
            correct_flag_reward=self._correct_flag_reward,
            false_positive_penalty=self._false_positive_penalty,
            ghost_clause_reward=self._ghost_clause_reward,
            submission_bonus=self._submission_bonus,
        )

        self._task_id: Optional[str] = None
        self._episode_id: Optional[str] = None
        self._active_flags: List[ActiveFlag] = []
        self._current_step: int = 0
        self._max_steps: int = 0
        self._cumulative_reward: float = 0.0
        self._done: bool = False
        self._last_grade: Optional[GradeResult] = None

    # ------------------------------------------------------------------
    # reset()
    # ------------------------------------------------------------------

    def reset(self, task_id: str) -> Observation:
        """Initialize a new episode for the given task."""
        if task_id not in self._task_configs:
            raise ValueError(
                f"Unknown task '{task_id}'. "
                f"Available: {list(self._task_configs.keys())}"
            )

        task_cfg = self._task_configs[task_id]
        contract_path = BASE_DIR / task_cfg["contract_file"]

        self._engine = DocumentEngine(window_size=self._window_size)
        self._engine.load_contract(contract_path)

        self._task_id = task_id
        self._episode_id = str(uuid.uuid4())
        self._active_flags = []
        self._current_step = 0
        self._max_steps = task_cfg.get("max_steps", 30)
        self._cumulative_reward = 0.0
        self._done = False
        self._last_grade = None

        return self._build_observation(
            reward=0.0,
            message=f"Episode started. Task: '{task_id}'. "
                    f"Review the contract and flag all policy violations. "
                    f"Call SubmitAudit when finished.",
        )

    # ------------------------------------------------------------------
    # step()
    # ------------------------------------------------------------------

    def step(self, action: Action) -> Observation:
        """Process one agent action and return the next observation."""
        if self._done:
            return self._build_observation(
                reward=0.0,
                message="Episode is already done. Call reset() to start a new episode.",
            )

        self._current_step += 1
        reward = 0.0
        message = None

        if isinstance(action, Scroll):
            moved, msg = self._engine.scroll(action.direction)
            message = msg
        elif isinstance(action, FlagRisk):
            reward, message = self._handle_flag_risk(action)
        elif isinstance(action, FlagMissing):
            reward, message = self._handle_flag_missing(action)
        elif isinstance(action, SubmitAudit):
            reward, message = self._handle_submit_audit(action)
        else:
            message = f"Unknown action type: {type(action).__name__}"

        if self._current_step >= self._max_steps and not self._done:
            self._done = True
            message = (message or "") + " [MAX STEPS REACHED — episode terminated]"

        self._cumulative_reward = round(self._cumulative_reward + reward, 4)
        return self._build_observation(reward=reward, message=message)

    # ------------------------------------------------------------------
    # state()
    # ------------------------------------------------------------------

    def state(self) -> AuditState:
        """Return a full JSON-serializable snapshot of the current episode state."""
        return AuditState(
            task_id=self._task_id or "",
            contract_id=self._engine.contract_id,
            contract_title=self._engine.contract_title,
            clause_ptr=self._engine.ptr,
            total_clauses=self._engine.total_clauses,
            current_step=self._current_step,
            max_steps=self._max_steps,
            active_flags=self._active_flags,
            cumulative_reward=self._cumulative_reward,
            done=self._done,
            episode_id=self._episode_id or "",
        )

    # ------------------------------------------------------------------
    # Action Handlers
    # ------------------------------------------------------------------

    def _handle_flag_risk(self, action: FlagRisk) -> Tuple[float, str]:
        """Process a FlagRisk action and compute incremental reward."""
        for existing in self._active_flags:
            if (
                existing.flag_type == "risk"
                and existing.clause_id == action.clause_id
                and existing.rule_id == action.rule_id
            ):
                return 0.0, f"Clause {action.clause_id} already flagged with rule {action.rule_id}."

        clause = self._engine.get_clause_by_id(action.clause_id)
        if clause is None:
            return -self._false_positive_penalty, (
                f"Clause ID {action.clause_id} does not exist. "
                f"Valid range: 0–{self._engine.total_clauses - 1}."
            )

        flag = ActiveFlag(
            flag_type="risk",
            clause_id=action.clause_id,
            reason=action.reason,
            rule_id=action.rule_id,
            step_raised=self._current_step,
        )
        self._active_flags.append(flag)

        gt_flags = self._engine.get_all_ground_truth_flags()
        is_correct = any(gt["clause_id"] == action.clause_id for gt in gt_flags)

        if is_correct:
            return self._correct_flag_reward, f"Risk flagged on Clause {action.clause_id}. Recorded."
        else:
            return -self._false_positive_penalty, (
                f"Risk flagged on Clause {action.clause_id}. Recorded. "
                f"(Review carefully — this may not match policy.)"
            )

    def _handle_flag_missing(self, action: FlagMissing) -> Tuple[float, str]:
        """Process a FlagMissing (Ghost Clause) action."""
        normalized = action.clause_type.upper().replace(" ", "_").replace("-", "_")

        for existing in self._active_flags:
            if (
                existing.flag_type == "missing"
                and existing.clause_type
                and existing.clause_type.upper().replace(" ", "_") == normalized
            ):
                return 0.0, f"Missing section '{action.clause_type}' already flagged."

        flag = ActiveFlag(
            flag_type="missing",
            clause_type=action.clause_type,
            reason=action.reason,
            step_raised=self._current_step,
        )
        self._active_flags.append(flag)

        gt_missing = self._engine.get_missing_sections_ground_truth()
        is_correct = any(
            normalized in (
                m.get("section_type", "").upper().replace(" ", "_"),
                m.get("full_name", "").upper().replace(" ", "_"),
            )
            or m.get("section_type", "").upper() in normalized
            for m in gt_missing
        )

        if is_correct:
            return self._ghost_clause_reward, (
                f"Ghost clause detected: '{action.clause_type}' correctly identified as missing."
            )
        else:
            return -self._false_positive_penalty, (
                f"Missing section '{action.clause_type}' flagged. Recorded. "
                f"(Verify this is required for this contract type.)"
            )

    def _handle_submit_audit(self, action: SubmitAudit) -> Tuple[float, str]:
        """Process SubmitAudit — run full grading and end the episode."""
        self._done = True

        grade = self._grader.grade(
            task_id=self._task_id or "",
            episode_id=self._episode_id or "",
            agent_flags=self._active_flags,
            ground_truth_clause_flags=self._engine.get_all_ground_truth_flags(),
            ground_truth_missing_sections=self._engine.get_missing_sections_ground_truth(),
            steps_taken=self._current_step,
            cumulative_reward=self._cumulative_reward,
        )
        self._last_grade = grade

        msg = (
            f"Audit submitted. "
            f"F1={grade.f1_score:.3f} | "
            f"Precision={grade.precision:.3f} | "
            f"Recall={grade.recall:.3f} | "
            f"TP={grade.true_positives} FP={grade.false_positives} FN={grade.false_negatives} | "
            f"Ghost caught={grade.ghost_clause_caught} | "
            f"Success={grade.success}"
        )
        return self._submission_bonus, msg

    # ------------------------------------------------------------------
    # Observation Builder
    # ------------------------------------------------------------------

    def _build_observation(self, reward: float, message: Optional[str]) -> Observation:
        return Observation(
            window_text=self._engine.format_window_text(),
            clause_ptr=self._engine.ptr,
            total_clauses=self._engine.total_clauses,
            firm_guidelines=self._policy_text,
            task_description=self._task_configs.get(
                self._task_id or "", {}
            ).get("description", ""),
            active_flags=self._active_flags,
            current_step=self._current_step,
            max_steps=self._max_steps,
            window_lineage=self._engine.get_window_lineage(),
            done=self._done,
            reward=round(reward, 4),
            cumulative_reward=self._cumulative_reward,
            message=message,
        )

    @property
    def last_grade(self) -> Optional[GradeResult]:
        return self._last_grade