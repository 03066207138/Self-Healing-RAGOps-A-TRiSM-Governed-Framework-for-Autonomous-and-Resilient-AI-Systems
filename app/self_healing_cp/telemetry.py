"""
Agentic Telemetry Module — Research-Grade Version
-------------------------------------------------
Purpose:
- Compute honest telemetry metrics for Self-Healing RAGOps
- No artificial forcing of high coverage/faithfulness
- Supports raw metrics for thesis/research evaluation
"""

from typing import List, Dict, Any
from datetime import datetime
import numpy as np
import json
import os


# ============================================================
# Cost Computation
# ============================================================

def estimate_cost_usd(tokens_in, tokens_out, price_in, price_out, retrieval_cost=0.0):
    return (tokens_in * price_in) + (tokens_out * price_out) + retrieval_cost


# ============================================================
# Text Helpers
# ============================================================

def split_into_sentences(text: str) -> List[str]:
    if not text:
        return []

    text = text.replace("\n", " ")
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    return sentences


def _safe_clip(value: float, min_v: float = 0.0, max_v: float = 1.0) -> float:
    return round(max(min_v, min(max_v, value)), 3)


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Computes cosine similarity matrix safely.
    Assumes embeddings may or may not be normalized.
    """
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return a_norm @ b_norm.T


# ============================================================
# Coverage@K
# ============================================================

def coverage_at_k(answer, passages, embed_fn, sim_threshold=0.60):
    """
    Measures how much of the generated answer is semantically covered
    by retrieved passages.

    Returns:
    - 0.0 to 1.0
    - No artificial boosting
    """

    if not passages or not answer or not answer.strip():
        return 0.0

    try:
        sentences = split_into_sentences(answer)

        if not sentences:
            return 0.0

        sent_embs = embed_fn(sentences)
        ctx_embs = embed_fn(list(passages))

        sims = _cosine_matrix(sent_embs, ctx_embs)

        covered = 0
        for row in sims:
            if float(np.max(row)) >= sim_threshold:
                covered += 1

        raw_cov = covered / max(1, len(sentences))
        return _safe_clip(raw_cov)

    except Exception as e:
        print("[telemetry] coverage_at_k error:", str(e))
        return 0.0


# ============================================================
# Faithfulness
# ============================================================

def faithfulness(answer, passages, embed_fn, sim_threshold=0.65):
    """
    Measures grounding faithfulness:
    how close the answer is to the retrieved context.

    This is semantic faithfulness, not perfect factual verification.
    """

    if not passages or not answer or not answer.strip():
        return 0.0

    try:
        answer_emb = embed_fn([answer])
        ctx_text = " ".join(passages)
        ctx_emb = embed_fn([ctx_text])

        sim = float(_cosine_matrix(answer_emb, ctx_emb)[0][0])
        return _safe_clip(sim)

    except Exception as e:
        print("[telemetry] faithfulness error:", str(e))
        return 0.0


# ============================================================
# Semantic Drift
# ============================================================

def semantic_drift(curr: np.ndarray, ref: np.ndarray) -> float:
    """
    Measures semantic drift between current embeddings and reference embeddings.

    Higher value = more drift.
    """

    if curr is None or ref is None:
        return 0.0

    if curr.size == 0 or ref.size == 0:
        return 0.0

    try:
        sims = _cosine_matrix(curr, ref)
        max_sims = np.max(sims, axis=1)

        drift = 1.0 - float(np.mean(max_sims))
        return _safe_clip(drift)

    except Exception as e:
        print("[telemetry] semantic_drift error:", str(e))
        return 0.0


# ============================================================
# Novelty Rate
# ============================================================

def novelty_rate(answer, prev_answers, embed_fn):
    """
    Measures how different current answer is from previous answers.
    Higher novelty means answer is less similar to previous outputs.
    """

    if not answer or not answer.strip():
        return 0.0

    if not prev_answers:
        return 0.0

    try:
        ans_emb = embed_fn([answer])
        prev_embs = embed_fn(prev_answers)

        sims = _cosine_matrix(ans_emb, prev_embs)
        max_sim = float(np.max(sims))

        novelty = 1.0 - max_sim
        return _safe_clip(novelty)

    except Exception as e:
        print("[telemetry] novelty_rate error:", str(e))
        return 0.0


# ============================================================
# Hallucination Frequency
# ============================================================

def hallucination_frequency(answer, passages, embed_fn, sim_threshold=0.40):
    """
    Estimates hallucination frequency:
    sentence is treated as unsupported if it has low similarity
    with all retrieved passages.

    Higher value = more hallucination risk.
    """

    if not passages or not answer or not answer.strip():
        return 0.0

    try:
        sentences = split_into_sentences(answer)

        if not sentences:
            return 0.0

        sent_embs = embed_fn(sentences)
        ctx_embs = embed_fn(list(passages))

        sims = _cosine_matrix(sent_embs, ctx_embs)

        unsupported = 0
        for row in sims:
            if float(np.max(row)) < sim_threshold:
                unsupported += 1

        rate = unsupported / max(1, len(sentences))
        return _safe_clip(rate)

    except Exception as e:
        print("[telemetry] hallucination_frequency error:", str(e))
        return 0.0


# ============================================================
# Governance Score
# ============================================================

def compute_governance_score(
    faith,
    cov,
    latency,
    halluc_rate=0.0,
    drift=0.0,
    cost_usd=0.0,
    latency_limit_ms=3000.0,
    cost_limit_usd=0.03
):
    """
    TRiSM-style governance score.

    Higher score = more trustworthy operational condition.
    """

    try:
        faith = float(faith)
        cov = float(cov)
        halluc_rate = float(halluc_rate)
        drift = float(drift)
        latency = float(latency)
        cost_usd = float(cost_usd)

        trust_base = (0.45 * faith) + (0.35 * cov)

        halluc_penalty = 0.25 * halluc_rate
        drift_penalty = 0.15 * drift

        latency_penalty = min(latency / latency_limit_ms, 2.0) * 0.10
        cost_penalty = min(cost_usd / cost_limit_usd, 2.0) * 0.05

        score = 100 * (
            trust_base
            - halluc_penalty
            - drift_penalty
            - latency_penalty
            - cost_penalty
        )

        return round(max(0.0, min(100.0, score)), 2)

    except Exception as e:
        print("[telemetry] governance_score error:", str(e))
        return 0.0


# ============================================================
# Recovery Efficiency
# ============================================================

def compute_recovery_efficiency(before: Dict[str, Any], after: Dict[str, Any]) -> float:
    """
    Measures how much system improved after healing.

    Positive value = healing improved system.
    Negative value = healing degraded system.
    """

    try:
        before_trust = (
            float(before.get("faithfulness", 0.0))
            + float(before.get("coverage_at_k", 0.0))
            - float(before.get("hallucination_rate", 0.0))
            - float(before.get("semantic_drift", 0.0))
        )

        after_trust = (
            float(after.get("faithfulness", 0.0))
            + float(after.get("coverage_at_k", 0.0))
            - float(after.get("hallucination_rate", 0.0))
            - float(after.get("semantic_drift", 0.0))
        )

        return round(after_trust - before_trust, 3)

    except Exception as e:
        print("[telemetry] recovery_efficiency error:", str(e))
        return 0.0


# ============================================================
# Logging
# ============================================================

TELEMETRY_LOG_PATH = os.getenv("TELEMETRY_LOG_PATH", "telemetry_log.jsonl")


def log_action(summary):
    summary["timestamp"] = summary.get("timestamp", datetime.now().isoformat())

    log_dir = os.path.dirname(TELEMETRY_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    with open(TELEMETRY_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")


# ============================================================
# Metric Collector
# ============================================================

def collect_metrics(
    answer,
    passages,
    embed_fn,
    prev_embeddings=None,
    prev_answers=None,
    tokens_in=0,
    tokens_out=0,
    latency_ms=0.0,
    price_in=0.0,
    price_out=0.0
):
    """
    Main function used by RAG pipeline.
    Returns honest telemetry values.
    """

    cov = coverage_at_k(answer, passages, embed_fn)
    faith = faithfulness(answer, passages, embed_fn)
    halluc = hallucination_frequency(answer, passages, embed_fn)
    novelty = novelty_rate(answer, prev_answers or [], embed_fn)
    cost = estimate_cost_usd(tokens_in, tokens_out, price_in, price_out)

    drift = 0.0
    if prev_embeddings is not None and passages:
        try:
            curr = embed_fn(passages)
            drift = semantic_drift(curr, prev_embeddings)
        except Exception as e:
            print("[telemetry] drift collection error:", str(e))
            drift = 0.0

    governance = compute_governance_score(
        faith=faith,
        cov=cov,
        latency=latency_ms,
        halluc_rate=halluc,
        drift=drift,
        cost_usd=cost
    )

    return {
        "coverage_at_k": cov,
        "faithfulness": faith,
        "hallucination_rate": halluc,
        "novelty_rate": novelty,
        "semantic_drift": drift,
        "latency_ms": round(float(latency_ms), 3),
        "cost_usd": round(float(cost), 6),
        "governance_score": governance,
    }