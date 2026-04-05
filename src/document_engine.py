# Location: aldr/src/document_engine.py

"""
DocumentEngine: D-AST (Document Abstract Syntax Tree) core.

Parses JSON contracts into addressable Clause nodes and manages the
sliding window view. Enables O(1) state lookups and deterministic grading.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.models import ActiveFlag, LineageEntry, Observation


# ---------------------------------------------------------------------------
# Clause Node (the D-AST node)
# ---------------------------------------------------------------------------

@dataclass
class Clause:
    id: int
    type: str
    title: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    ground_truth_flags: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "Clause":
        return cls(
            id=data["id"],
            type=data.get("type", "UNKNOWN"),
            title=data.get("title", "Untitled"),
            text=data["text"],
            metadata=data.get("metadata", {}),
            ground_truth_flags=data.get("ground_truth_flags", []),
        )

    def get_lineage(self) -> List[LineageEntry]:
        raw = self.metadata.get("lineage", [])
        entries = []
        for entry in raw:
            try:
                entries.append(LineageEntry(**entry))
            except Exception:
                pass
        return entries

    def format_for_window(self, show_lineage: bool = True) -> str:
        """Format a clause for display in the observation window."""
        lines = [
            f"--- CLAUSE {self.id}: {self.title} ---",
            f"[Type: {self.type}]",
            "",
            self.text,
        ]
        if show_lineage and self.metadata.get("lineage"):
            lines.append("")
            lines.append("[Lineage History]")
            for entry in self.get_lineage():
                note_str = f" | Note: {entry.note}" if entry.note else ""
                lines.append(f"  • {entry.action} ({entry.party}, {entry.date}){note_str}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# DocumentEngine
# ---------------------------------------------------------------------------

class DocumentEngine:
    """
    Loads a JSON contract and manages the D-AST state for an episode.

    The engine exposes a sliding window of `window_size` clauses at a time,
    forcing the agent to scroll through the document — simulating real-world
    document review workflows and testing long-term memory.
    """

    def __init__(self, window_size: int = 3):
        self.window_size = window_size
        self._clauses: List[Clause] = []
        self._missing_sections: List[Dict[str, Any]] = []
        self._contract_meta: Dict[str, Any] = {}
        self._ptr: int = 0
        self._loaded: bool = False

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_contract(self, contract_path: Path) -> None:
        """Parse a JSON contract file into D-AST clause nodes."""
        with open(contract_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._contract_meta = {
            "contract_id": data.get("contract_id", "UNKNOWN"),
            "contract_title": data.get("contract_title", "Untitled Contract"),
            "parties": data.get("parties", {}),
            "effective_date": data.get("effective_date", ""),
            "involves_personal_data": data.get("involves_personal_data", False),
            "task_summary": data.get("task_summary", {}),
        }
        self._clauses = [Clause.from_dict(c) for c in data.get("clauses", [])]
        self._missing_sections = data.get("missing_sections", [])
        self._ptr = 0
        self._loaded = True

    def reset_pointer(self) -> None:
        """Reset the clause pointer to the beginning of the document."""
        self._ptr = 0

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def scroll(self, direction: str) -> Tuple[bool, str]:
        """
        Move the window pointer.
        Returns (moved: bool, message: str).
        """
        if not self._loaded:
            return False, "No contract loaded."

        if direction == "forward":
            new_ptr = self._ptr + self.window_size
            if new_ptr >= len(self._clauses):
                return False, "Already at the end of the document."
            self._ptr = new_ptr
            return True, f"Scrolled forward to clause {self._ptr}."
        elif direction == "backward":
            new_ptr = self._ptr - self.window_size
            if new_ptr < 0:
                new_ptr = 0
            if new_ptr == self._ptr:
                return False, "Already at the beginning of the document."
            self._ptr = new_ptr
            return True, f"Scrolled backward to clause {self._ptr}."
        else:
            return False, f"Unknown direction: '{direction}'. Use 'forward' or 'backward'."

    # ------------------------------------------------------------------
    # Window View
    # ------------------------------------------------------------------

    def get_window(self) -> List[Clause]:
        """Return the current slice of clauses in the window."""
        return self._clauses[self._ptr: self._ptr + self.window_size]

    def format_window_text(self) -> str:
        """Return formatted text for the current window."""
        window = self.get_window()
        if not window:
            return "[End of document]"
        sections = [c.format_for_window(show_lineage=True) for c in window]
        header = (
            f"=== DOCUMENT: {self._contract_meta.get('contract_title', '')} ===\n"
            f"Showing clauses {self._ptr}–{self._ptr + len(window) - 1} "
            f"of {len(self._clauses) - 1}\n"
        )
        return header + "\n\n".join(sections)

    def get_window_lineage(self) -> List[List[LineageEntry]]:
        """Return lineage for each clause in the current window."""
        return [c.get_lineage() for c in self.get_window()]

    # ------------------------------------------------------------------
    # Clause Access (O(1) by ID)
    # ------------------------------------------------------------------

    def get_clause_by_id(self, clause_id: int) -> Optional[Clause]:
        if 0 <= clause_id < len(self._clauses):
            return self._clauses[clause_id]
        return None

    def clause_in_current_window(self, clause_id: int) -> bool:
        window_ids = {c.id for c in self.get_window()}
        return clause_id in window_ids

    # ------------------------------------------------------------------
    # Ground Truth Extraction (for grader)
    # ------------------------------------------------------------------

    def get_all_ground_truth_flags(self) -> List[Dict[str, Any]]:
        """Collect all ground truth violations across all clauses."""
        all_flags = []
        for clause in self._clauses:
            for flag in clause.ground_truth_flags:
                all_flags.append({
                    "clause_id": clause.id,
                    "rule_id": flag.get("rule_id"),
                    "reason": flag.get("reason", ""),
                })
        return all_flags

    def get_missing_sections_ground_truth(self) -> List[Dict[str, Any]]:
        """Return the list of sections that should be present but are missing."""
        return self._missing_sections

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def total_clauses(self) -> int:
        return len(self._clauses)

    @property
    def ptr(self) -> int:
        return self._ptr

    @property
    def contract_id(self) -> str:
        return self._contract_meta.get("contract_id", "UNKNOWN")

    @property
    def contract_title(self) -> str:
        return self._contract_meta.get("contract_title", "Untitled")

    @property
    def involves_personal_data(self) -> bool:
        return self._contract_meta.get("involves_personal_data", False)

    @property
    def is_at_end(self) -> bool:
        return self._ptr + self.window_size >= len(self._clauses)

    @property
    def is_loaded(self) -> bool:
        return self._loaded