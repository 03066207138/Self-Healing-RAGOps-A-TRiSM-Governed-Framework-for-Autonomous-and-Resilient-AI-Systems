"""
Agentic Self-Healing Orchestrator
---------------------------------
ZSM-inspired healing agent:
Detect -> Diagnose -> Decide -> Act -> Reward Update
"""

import logging
import random
from datetime import datetime
from typing import Dict, List, Callable, Any, Optional

logger = logging.getLogger(__name__)


# ============================================================
# 🔧 Healing Policies
# MUST MATCH anomaly.anomaly_type
# ============================================================

HEALING_POLICIES = {
    "retrieval_failure": ["increase_k_cb", "switch_retriever_cb", "reindex_cb"],
    "mixed_failure": ["increase_k_cb", "tighten_prompt_cb"],
    "latency_spike": ["shrink_context_cb", "scale_out_cb"],
    "coverage_drop": ["increase_k_cb"],
    "faithfulness_drop": ["tighten_prompt_cb"],
    "hallucination_spike": ["tighten_prompt_cb", "increase_k_cb"],
    "retrieval_drift": ["switch_retriever_cb", "reindex_cb"],
    "cost_overrun": ["shrink_context_cb", "fallback_llm_cb"],
    "trust_degradation": ["tighten_prompt_cb", "shrink_context_cb"],
}

# ============================================================
# 🤖 Lightweight Reward-Based Learning Agent
# ============================================================

class LearningAgent:
    def __init__(self, exploration_rate: float = 0.15):
        self.q_table: Dict[str, float] = {}
        self.exploration_rate = exploration_rate

    def choose_action(
        self,
        anomaly_type: str,
        possible_actions: List[str]
    ) -> Optional[str]:

        if not possible_actions:
            return None

        # Exploration
        if random.random() < self.exploration_rate:
            return random.choice(possible_actions)

        # Exploitation
        scores = {
            action: self.q_table.get(f"{anomaly_type}:{action}", 0.0)
            for action in possible_actions
        }

        return max(scores, key=scores.get)

    def update_reward(
        self,
        anomaly_type: str,
        action: str,
        reward: float
    ) -> None:

        key = f"{anomaly_type}:{action}"
        old_value = self.q_table.get(key, 0.0)

        learning_rate = 0.5
        new_value = old_value + learning_rate * (reward - old_value)

        self.q_table[key] = new_value

        logger.info(f"[RL] Updated Q({key}) = {new_value:.3f}")


# ============================================================
# 🛡 Governance Agent
# ============================================================

class GovernanceAgent:
    """
    Blocks unsafe or costly actions.
    """

    RESTRICTED = ["scale_out_cb", "fallback_llm_cb"]

    def is_allowed(self, action: str) -> bool:
        return action not in self.RESTRICTED


# ============================================================
# 🔧 Safe Callback Executor
# ============================================================

def run_callback(name: str, cb: Callable):
    try:
        logger.info(f"[heal] Running callback '{name}'")
        result = cb()
        logger.info(f"[heal] SUCCESS '{name}' -> {result}")
        return True, result

    except Exception as e:
        logger.error(f"[heal] FAILED '{name}' -> {e}")
        return False, str(e)


# ============================================================
# 🎯 Reward Calculation
# ============================================================

def calculate_reward(
    before_metrics: Dict[str, Any],
    action_success: bool
) -> float:
    """
    Lightweight reward calculation.

    Since current pipeline does not yet re-run after healing,
    reward is estimated from anomaly severity + successful action.

    Later, for stronger research:
    reward = after_trust_score - before_trust_score
    """

    if not action_success:
        return -0.30

    faith = float(before_metrics.get("faithfulness", 0.0))
    halluc = float(before_metrics.get("hallucination_rate", 0.0))
    coverage = float(before_metrics.get("coverage_at_k", 0.0))
    governance = float(before_metrics.get("governance_score", 100.0))

    # Severity-based estimated gain
    faith_gap = max(0.0, 0.90 - faith)
    halluc_gap = max(0.0, halluc - 0.10)
    coverage_gap = max(0.0, 0.95 - coverage)
    governance_gap = max(0.0, (70 - governance) / 100)

    reward = (
        0.35 * faith_gap +
        0.35 * halluc_gap +
        0.20 * coverage_gap +
        0.10 * governance_gap
    )

    # Minimum positive reward if callback succeeded
    reward = max(0.05, reward)

    return round(min(reward, 1.0), 3)


# ============================================================
# 🧠 Healing Agent
# ============================================================

class HealingAgent:
    def __init__(self):
        self.learning = LearningAgent()
        self.gov = GovernanceAgent()
        self.history: List[Dict[str, Any]] = []

    def heal(
        self,
        before_metrics: Dict[str, Any],
        callbacks: Dict[str, Callable]
    ) -> Dict[str, Any]:

        anomaly_type = before_metrics.get("anomaly_type")

        # If no anomaly -> skip
        if anomaly_type in [None, "—"]:
            return {
                "status": "healthy",
                "actions": [],
                "healing_action": "—",
                "reward": 0.0,
                "status_after_heal": "healthy",
            }

        logger.warning(f"[detect] Anomaly detected -> {anomaly_type}")

        # Plan actions based on policy
        possible_actions = HEALING_POLICIES.get(anomaly_type, [])

        if not possible_actions:
            return {
                "status": "unhandled_anomaly",
                "actions": [],
                "healing_action": "—",
                "reward": 0.0,
                "status_after_heal": "unhandled",
                "message": f"No policy for anomaly '{anomaly_type}'",
            }

        # Learning agent selects best action
        action = self.learning.choose_action(anomaly_type, possible_actions)

        if not action:
            return {
                "status": "failed",
                "actions": [],
                "healing_action": "—",
                "reward": -0.30,
                "status_after_heal": "failed",
                "message": "No action selected",
            }

        # Governance check
        if not self.gov.is_allowed(action):
            logger.warning(
                f"[TRiSM] Action '{action}' blocked -> fallback to 'increase_k_cb'"
            )
            action = "increase_k_cb"

        # Execute selected action
        cb = callbacks.get(action)

        if not cb:
            reward = -0.30
            self.learning.update_reward(anomaly_type, action, reward)

            return {
                "status": "failed",
                "actions": [action],
                "healing_action": action,
                "reward": reward,
                "status_after_heal": "failed",
                "message": "Callback not implemented",
            }

        ok, callback_result = run_callback(action, cb)

        # Realistic reward instead of always 1.0
        reward = calculate_reward(before_metrics, ok)

        self.learning.update_reward(anomaly_type, action, reward)

        summary = {
            "anomaly": anomaly_type,
            "actions": [action],
            "healing_action": action,
            "reward": round(reward, 3),
            "status_after_heal": "healthy" if ok else "failed",
            "callback_result": callback_result,
            "timestamp": datetime.now().isoformat(),
        }

        self.history.append(summary)

        return summary