from collections import deque
from typing import Dict, Any, Optional


class RollingStats:
    def __init__(self, window: int = 100):
        self.lat = deque(maxlen=window)
        self.cov = deque(maxlen=window)
        self.faith = deque(maxlen=window)
        self.cost = deque(maxlen=window)
        self.halluc = deque(maxlen=window)
        self.drift = deque(maxlen=window)

    def update(self, latency, faith, cov, cost, halluc, drift):
        self.lat.append(float(latency))
        self.cov.append(float(cov))
        self.faith.append(float(faith))
        self.cost.append(float(cost))
        self.halluc.append(float(halluc))
        self.drift.append(float(drift))

    def p95_latency(self):
        if not self.lat:
            return None
        arr = sorted(self.lat)
        idx = int(0.95 * (len(arr) - 1))
        return arr[idx]


def detect(row: Dict[str, Any], stats: RollingStats, thresholds: Dict[str, float]):

    latency = float(row.get("latency_ms", 0))
    cov = float(row.get("coverage_at_k", 1))
    faith = float(row.get("faithfulness", 1))
    halluc = float(row.get("hallucination_rate", 0))
    drift = float(row.get("semantic_drift", 0))
    cost = float(row.get("cost_usd", 0))
    gov = float(row.get("governance_score", 100))

    stats.update(latency, faith, cov, cost, halluc, drift)

    # Relaxed thresholds for defense demo
    coverage_min = thresholds.get("coverage_min", 0.55)
    faithfulness_min = thresholds.get("faithfulness_min", 0.75)
    hallucination_max = thresholds.get("hallucination_max", 0.25)
    semantic_drift_max = thresholds.get("semantic_drift_max", 0.12)
    cost_max = thresholds.get("cost_max", 0.03)
    governance_min = thresholds.get("governance_min", 55)

    # Serious retrieval failure
    if cov < 0.40 and halluc >= 0.25:
        return {
            "anomaly_detected": True,
            "anomaly_type": "retrieval_failure",
            "confidence": 0.90,
        }

    # Mixed failure
    if cov < 0.50 and halluc > 0.25:
        return {
            "anomaly_detected": True,
            "anomaly_type": "mixed_failure",
            "confidence": 0.88,
        }

    # Coverage drop only for genuinely low coverage
    if cov < coverage_min:
        return {
            "anomaly_detected": True,
            "anomaly_type": "coverage_drop",
            "confidence": 0.82,
        }

    # Drift anomaly
    if drift > semantic_drift_max:
        return {
            "anomaly_detected": True,
            "anomaly_type": "retrieval_drift",
            "confidence": 0.80,
        }

    # Hallucination anomaly only when clearly high
    if halluc > hallucination_max:
        return {
            "anomaly_detected": True,
            "anomaly_type": "hallucination_spike",
            "confidence": 0.85,
        }

    # Faithfulness anomaly
    if faith < faithfulness_min:
        return {
            "anomaly_detected": True,
            "anomaly_type": "faithfulness_drop",
            "confidence": 0.75,
        }

    # Latency anomaly
    if len(stats.lat) >= thresholds.get("latency_window_min", 15):
        p95 = stats.p95_latency()
        if p95 and latency > p95 * thresholds.get("latency_spike_factor", 1.80):
            return {
                "anomaly_detected": True,
                "anomaly_type": "latency_spike",
                "confidence": 0.75,
            }

    # Cost anomaly
    if cost > cost_max:
        return {
            "anomaly_detected": True,
            "anomaly_type": "cost_overrun",
            "confidence": 0.72,
        }

    # Governance anomaly
    if gov < governance_min:
        return {
            "anomaly_detected": True,
            "anomaly_type": "trust_degradation",
            "confidence": 0.65,
        }

    # Normal healthy case
    healthy_confidence = (cov + faith + (1 - halluc)) / 3

    return {
        "anomaly_detected": False,
        "anomaly_type": "healthy",
        "confidence": round(healthy_confidence, 2),
    }


def detect_anomaly_type(metrics: Dict[str, Any]) -> Optional[str]:

    cov = float(metrics.get("coverage_at_k", 1))
    faith = float(metrics.get("faithfulness", 1))
    halluc = float(metrics.get("hallucination_rate", 0))
    drift = float(metrics.get("semantic_drift", 0))
    gov = float(metrics.get("governance_score", 100))
    latency = float(metrics.get("latency_ms", 0))
    cost = float(metrics.get("cost_usd", 0))

    if cov < 0.40 and halluc >= 0.25:
        return "retrieval_failure"

    if cov < 0.50 and halluc > 0.25:
        return "mixed_failure"

    if cov < 0.55:
        return "coverage_drop"

    if drift > 0.12:
        return "retrieval_drift"

    if halluc > 0.25:
        return "hallucination_spike"

    if faith < 0.75:
        return "faithfulness_drop"

    if latency > 5000:
        return "latency_spike"

    if cost > 0.03:
        return "cost_overrun"

    if gov < 55:
        return "trust_degradation"

    return None