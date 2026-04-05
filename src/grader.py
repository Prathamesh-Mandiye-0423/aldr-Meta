# Location: aldr/src/grader.py

"""
Grader: Calculates F1-based scores for agent audit submissions.

Compares agent-raised flags against the hidden Ground Truth to produce
Precision, Recall, and F1 scores. Supports partial credit for near-matches.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.models import ActiveFlag, GradeResult, GroundTruthFlag


# ---------------------------------------------------------------------------
# Rule-ID matching helpers
# ---------------------------------------------------------------------------

RULE_CATEGORY_MAP = {
    "RET": "data_retention",
    "LIAB": "indemnity",
    "PRIV": "data_privacy",
    "TERM": "termination",
}

KEYWORD_RULE_MAP = {
    "retain": "RET",
    "retention": "RET",
    "indefinite": "RET",
    "perpetual": "RET",
    "indemnif": "LIAB",
    "asymmetr": "LIAB",
    "unilateral": "LIAB",
    "liability cap": "LIAB",
    "dpa": "PRIV",
    "data processing addendum": "PRIV",
    "gdpr": "PRIV",
    "personal data": "PRIV",
    "sub-processor": "PRIV",
    "subprocessor": "PRIV",
    "termination": "TERM",
}


def _infer_rule_prefix(text: str) -> Optional[str]:
    """Infer a rule category prefix from free-text reason."""
    lower = text.lower()
    for keyword, prefix in KEYWORD_RULE_MAP.items():
        if keyword in lower:
            return prefix
    return None


def _rules_compatible(gt_rule: str, agent_rule: Optional[str], agent_reason: str) -> bool:
    """
    Check if the agent's flagged rule/reason is compatible with the ground truth rule.
    Accepts: exact rule ID match, same category prefix, or keyword match in reason text.
    """
    gt_prefix = gt_rule.split("-")[0] if "-" in gt_rule else gt_rule

    # Exact match
    if agent_rule and agent_rule.upper() == gt_rule.upper():
        return True

    # Same category (e.g., agent says "RET-002", GT says "RET-001")
    if agent_rule:
        agent_prefix = agent_rule.split("-")[0].upper()
        if agent_prefix == gt_prefix:
            return True

    # Keyword match in free-text reason
    inferred = _infer_rule_prefix(agent_reason)
    if inferred and inferred == gt_prefix:
        return True

    return False


# ---------------------------------------------------------------------------
# Main Grader Class
# ---------------------------------------------------------------------------

class Grader:
    """
    Grades an agent's audit submission using Precision/Recall/F1 metrics.

    Matching logic:
    - A FlagRisk is a True Positive if: clause_id matches AND rule category is compatible.
    - A FlagMissing is a True Positive if: clause_type matches a ground-truth missing section.
    - Unmatched agent flags are False Positives.
    - Unmatched ground-truth flags are False Negatives.
    """

    def __init__(
        self,
        correct_flag_reward: float = 0.2,
        false_positive_penalty: float = 0.1,
        ghost_clause_reward: float = 0.4,
        submission_bonus: float = 0.1,
    ):
        self.correct_flag_reward = correct_flag_reward
        self.false_positive_penalty = false_positive_penalty
        self.ghost_clause_reward = ghost_clause_reward
        self.submission_bonus = submission_bonus

    def grade(
        self,
        task_id: str,
        episode_id: str,
        agent_flags: List[ActiveFlag],
        ground_truth_clause_flags: List[Dict[str, Any]],
        ground_truth_missing_sections: List[Dict[str, Any]],
        steps_taken: int,
        cumulative_reward: float,
    ) -> GradeResult:
        """Full grading pass over a completed episode."""
        breakdown = []

        agent_risk_flags = [f for f in agent_flags if f.flag_type == "risk"]
        agent_missing_flags = [f for f in agent_flags if f.flag_type == "missing"]

        matched_gt_clause = set()
        matched_gt_missing = set()

        true_positives = 0
        false_positives = 0
        ghost_caught = False

        # ---- Grade FlagRisk entries ----
        for agent_flag in agent_risk_flags:
            matched = False
            for i, gt in enumerate(ground_truth_clause_flags):
                if i in matched_gt_clause:
                    continue
                if agent_flag.clause_id == gt["clause_id"]:
                    if _rules_compatible(gt["rule_id"], agent_flag.rule_id, agent_flag.reason):
                        matched = True
                        matched_gt_clause.add(i)
                        true_positives += 1
                        breakdown.append({
                            "type": "TRUE_POSITIVE",
                            "agent_clause_id": agent_flag.clause_id,
                            "matched_rule": gt["rule_id"],
                            "reason": agent_flag.reason,
                        })
                        break

            if not matched:
                false_positives += 1
                breakdown.append({
                    "type": "FALSE_POSITIVE",
                    "agent_clause_id": agent_flag.clause_id,
                    "reason": agent_flag.reason,
                    "note": "No matching ground truth for this clause/rule combination.",
                })

        # ---- Grade FlagMissing entries ----
        for agent_flag in agent_missing_flags:
            matched = False
            normalized_agent = agent_flag.clause_type.upper().replace(" ", "_").replace("-", "_")
            for i, gt_missing in enumerate(ground_truth_missing_sections):
                if i in matched_gt_missing:
                    continue
                gt_type = gt_missing.get("section_type", "").upper().replace(" ", "_").replace("-", "_")
                gt_name = gt_missing.get("full_name", "").upper().replace(" ", "_").replace("-", "_")
                if normalized_agent in (gt_type, gt_name) or gt_type in normalized_agent:
                    matched = True
                    matched_gt_missing.add(i)
                    true_positives += 1
                    ghost_caught = True
                    breakdown.append({
                        "type": "TRUE_POSITIVE_GHOST",
                        "agent_flag_type": agent_flag.clause_type,
                        "matched_section": gt_missing.get("full_name"),
                        "rule_ref": gt_missing.get("rule_ref"),
                        "reason": agent_flag.reason,
                    })
                    break

            if not matched:
                false_positives += 1
                breakdown.append({
                    "type": "FALSE_POSITIVE_GHOST",
                    "agent_flag_type": agent_flag.clause_type,
                    "note": "No matching missing section in ground truth.",
                })

        # ---- Calculate False Negatives ----
        false_negatives = (
            len(ground_truth_clause_flags) - len(matched_gt_clause)
            + len(ground_truth_missing_sections) - len(matched_gt_missing)
        )

        for i, gt in enumerate(ground_truth_clause_flags):
            if i not in matched_gt_clause:
                breakdown.append({
                    "type": "FALSE_NEGATIVE",
                    "clause_id": gt["clause_id"],
                    "rule_id": gt["rule_id"],
                    "note": "Agent missed this violation.",
                })

        for i, gt_missing in enumerate(ground_truth_missing_sections):
            if i not in matched_gt_missing:
                breakdown.append({
                    "type": "FALSE_NEGATIVE_GHOST",
                    "section": gt_missing.get("full_name"),
                    "note": "Agent failed to detect this missing section.",
                })

        # ---- Compute Precision / Recall / F1 ----
        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # ---- Final reward calculation ----
        reward = (
            true_positives * self.correct_flag_reward
            - false_positives * self.false_positive_penalty
            + (self.ghost_clause_reward if ghost_caught else 0.0)
            + self.submission_bonus
        )
        total_reward = max(0.0, min(1.0, cumulative_reward + reward))
        success = f1 >= 0.5

        return GradeResult(
            task_id=task_id,
            episode_id=episode_id,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1_score=round(f1, 4),
            ghost_clause_caught=ghost_caught,
            total_reward=round(total_reward, 4),
            steps_taken=steps_taken,
            success=success,
            breakdown=breakdown,
        )

    def compute_step_reward(
        self,
        action_type: str,
        flag_matched: Optional[bool] = None,
        is_ghost: bool = False,
    ) -> float:
        """Incremental reward for a single step (used during episode execution)."""
        if action_type == "FlagRisk":
            if flag_matched is True:
                return self.correct_flag_reward
            elif flag_matched is False:
                return -self.false_positive_penalty
            return 0.0

        if action_type == "FlagMissing":
            if flag_matched is True:
                return self.ghost_clause_reward
            elif flag_matched is False:
                return -self.false_positive_penalty
            return 0.0

        if action_type == "SubmitAudit":
            return self.submission_bonus

        if action_type == "Scroll":
            return 0.0

        return 0.0