# app/self_healing_cp/learner.py

import json
import os
from typing import Dict, Any, List, Optional


class LearningMemory:
    """
    JSON-based memory for:
    - Verified Q/A pairs   (LLM got correct OR user corrected)
    - Failures            (LLM was wrong)
    
    This file now supports:
    - file_path=...   (required by main.py)
    - backward support for path=
    """

    def __init__(self, file_path: Optional[str] = None, path: Optional[str] = None):
        # -------------------------------
        # FIXED: accept file_path or path
        # -------------------------------
        self.path = file_path or path or "app/data/learning_memory.json"

        # Ensure directory exists
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

        # Create file if missing
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"verified": [], "failures": []}, f, indent=2)

    # ------------------------------------------------------
    # Internal load/save utilities
    # ------------------------------------------------------
    def _load(self) -> Dict[str, Any]:
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: Dict[str, Any]) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # ------------------------------------------------------
    # Add Verified Q/A (correct answers)
    # ------------------------------------------------------
    def add_verified_qa(self, query: str, answer: str) -> None:
        data = self._load()
        entry = {"query": query, "answer": answer}

        # Prevent duplicate verified entries
        if entry not in data["verified"]:
            data["verified"].append(entry)

        self._save(data)

    # ------------------------------------------------------
    # Add Failure (wrong answer)
    # ------------------------------------------------------
    def add_failure(self, query: str, wrong_answer: str, reason: str = "") -> None:
        data = self._load()
        data["failures"].append(
            {
                "query": query,
                "wrong_answer": wrong_answer,
                "reason": reason,
            }
        )
        self._save(data)

    # ------------------------------------------------------
    # Helper: return all verified QA
    # ------------------------------------------------------
    def get_verified(self) -> List[Dict[str, str]]:
        data = self._load()
        return data.get("verified", [])

    # ------------------------------------------------------
    # Helper: return all failures
    # ------------------------------------------------------
    def get_failures(self) -> List[Dict[str, Any]]:
        data = self._load()
        return data.get("failures", [])
