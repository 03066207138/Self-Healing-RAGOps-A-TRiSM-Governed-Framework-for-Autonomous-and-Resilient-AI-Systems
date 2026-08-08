# app/rag/pdf_router.py

import os
import time
from datetime import datetime, timezone
from typing import Dict, Any, List

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.self_healing_cp import telemetry, anomaly, policy, orchestrator
from app.self_healing_cp.metrics_logger import MetricsLogger
from app.self_healing_cp.learner import LearningMemory
from app.settings import settings

from app.rag.generator import generate_answer
from app.rag.pdf_store import PDF_DIR, list_docs, build_index_for_pdf, search_doc
from app.rag.pipeline import embed_texts


_HAS_RERANK = False
try:
    import numpy as np
    from sentence_transformers import CrossEncoder
    _cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    _HAS_RERANK = True
except Exception:
    np = None
    _cross = None


router = APIRouter(prefix="/pdfs", tags=["pdfs"])

logger = MetricsLogger("metrics_log.csv")
stats = anomaly.RollingStats(window=100)
learning = LearningMemory()
healing_agent = orchestrator.HealingAgent()


class QueryIn(BaseModel):
    query: str
    k: int | None = 8


@router.get("/")
def list_pdfs():
    return list_docs()


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe = "".join(c for c in file.filename if c.isalnum() or c in ("-", "_", ".")).strip(".")
    if not safe:
        safe = f"doc_{int(time.time())}.pdf"

    os.makedirs(PDF_DIR, exist_ok=True)
    save_path = os.path.join(PDF_DIR, safe)

    with open(save_path, "wb") as f:
        f.write(await file.read())

    doc_id = os.path.splitext(safe)[0]
    info = build_index_for_pdf(doc_id, save_path)
    return {"status": "ok", **info}


def _is_definition_query(q: str) -> bool:
    ql = q.lower().strip()
    starters = [
        "what is",
        "what are",
        "define",
        "definition of",
        "explain",
        "describe",
        "meaning of",
    ]
    return any(ql.startswith(s) for s in starters)


def _expand_query_for_retrieval(q: str) -> str:
    """
    Expands short/simple questions for better retrieval from long PDFs.
    The original question is still used for generation.
    """
    q_clean = q.strip()

    if not q_clean:
        return q_clean

    if _is_definition_query(q_clean):
        return (
            f"{q_clean}. definition concept meaning overview key characteristics "
            f"architecture features applications challenges survey paper"
        )

    if len(q_clean.split()) <= 4:
        return (
            f"{q_clean}. explanation overview concept key points "
            f"definition features applications"
        )

    return q_clean


def _dedupe_keep_order(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for p in passages:
        pid = p.get("id")
        if pid not in seen:
            out.append(p)
            seen.add(pid)
    return out


def _rerank_with_crossencoder(q: str, cands: List[Dict[str, Any]], keep: int = 8):
    if not (_HAS_RERANK and _cross and cands):
        return cands

    pairs = [(q, p["text"]) for p in cands]
    scores = _cross.predict(pairs)
    order = list(np.argsort(-np.array(scores)))[: min(keep, len(cands))]

    return [{**dict(cands[i]), "score": float(scores[i])} for i in order]


def _pdf_path_for_doc(doc_id: str) -> str:
    return os.path.join(PDF_DIR, f"{doc_id}.pdf")


@router.post("/{doc_id}/query")
def ask_pdf(doc_id: str, payload: QueryIn):
    q = payload.query.strip()

    if not q:
        raise HTTPException(status_code=400, detail="Query text is empty.")

    if not policy.prompt_is_safe(q):
        raise HTTPException(status_code=400, detail="Unsafe prompt detected.")

    retrieval_query = _expand_query_for_retrieval(q)

    k = min(payload.k or 8, 12)
    t0 = time.time()

    try:
        passages = search_doc(doc_id, retrieval_query, k=k)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"PDF '{doc_id}' not found or not indexed yet.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    answer, tokens_in, tokens_out = generate_answer(
        q,
        passages[:5] if passages else [],
        allow_citations=bool(passages)
    )

    latency_ms = (time.time() - t0) * 1000.0
    texts = [p["text"] for p in passages] if passages else []

    coverage = telemetry.coverage_at_k(answer, texts, embed_texts, 0.60) if texts else 0.0
    faithfulness = telemetry.faithfulness(answer, texts, embed_texts, 0.65) if texts else 0.0
    hallucination = telemetry.hallucination_frequency(answer, texts, embed_texts) if texts else 0.0
    semantic_drift = 0.0
    cost = telemetry.estimate_cost_usd(tokens_in, tokens_out, settings.PRICE_IN, settings.PRICE_OUT)

    governance_score = telemetry.compute_governance_score(
        faith=faithfulness,
        cov=coverage,
        latency=latency_ms,
        halluc_rate=hallucination,
        drift=semantic_drift,
        cost_usd=cost,
    )

    row: Dict[str, Any] = {
        "request_id": f"req_{int(datetime.now().timestamp())}",
        "ts_start": datetime.now(timezone.utc),
        "ts_end": datetime.now(timezone.utc),
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost,
        "k": len(passages),
        "retrieved_doc_ids": ",".join(str(p["id"]) for p in passages) if passages else "",
        "coverage_at_k": coverage,
        "faithfulness": faithfulness,
        "hallucination_rate": hallucination,
        "semantic_drift": semantic_drift,
        "governance_score": governance_score,
        "retriever_type": f"pdf:{doc_id}",
        "retrieval_query": retrieval_query,
        "healing_action": "" if passages else "no_context_fallback",
        "status_after_heal": "healthy" if passages else "no_context",
    }

    healed_from = None

    def _recompute_metrics(ctx: List[Dict[str, Any]], new_answer: str):
        texts2 = [p["text"] for p in ctx] if ctx else []

        cov2 = telemetry.coverage_at_k(new_answer, texts2, embed_texts, 0.60) if texts2 else 0.0
        faith2 = telemetry.faithfulness(new_answer, texts2, embed_texts, 0.65) if texts2 else 0.0
        halluc2 = telemetry.hallucination_frequency(new_answer, texts2, embed_texts) if texts2 else 0.0
        drift2 = 0.0

        gov2 = telemetry.compute_governance_score(
            faith=faith2,
            cov=cov2,
            latency=latency_ms,
            halluc_rate=halluc2,
            drift=drift2,
            cost_usd=cost,
        )
        return cov2, faith2, halluc2, drift2, gov2

    def _regenerate_and_apply(ctx: List[Dict[str, Any]], reason: str):
        nonlocal answer, tokens_in, tokens_out, passages, healed_from, row

        if not ctx:
            return False

        a2, ti2, to2 = generate_answer(q, ctx[:5], allow_citations=True)
        cov2, faith2, halluc2, drift2, gov2 = _recompute_metrics(ctx, a2)

        before_score = row["coverage_at_k"] + row["faithfulness"] - row["hallucination_rate"] - row["semantic_drift"]
        after_score = cov2 + faith2 - halluc2 - drift2

        if after_score > before_score or row["healing_action"] == "no_context_fallback":
            healed_from = {
                "coverage_at_k": row["coverage_at_k"],
                "faithfulness": row["faithfulness"],
                "hallucination_rate": row["hallucination_rate"],
                "semantic_drift": row["semantic_drift"],
                "governance_score": row["governance_score"],
            }

            answer = a2
            tokens_in = int(ti2)
            tokens_out = int(to2)
            passages = ctx

            row.update({
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "k": len(passages),
                "retrieved_doc_ids": ",".join(str(x["id"]) for x in passages),
                "coverage_at_k": cov2,
                "faithfulness": faith2,
                "hallucination_rate": halluc2,
                "semantic_drift": drift2,
                "governance_score": gov2,
                "status_after_heal": "healthy",
            })

            row["healing_action"] = (
                row["healing_action"] + ">" if row["healing_action"] else ""
            ) + reason
            return True

        return False

    def _heal_increase_k():
        k2 = min(16, max(k, 8) + 4)
        more = search_doc(doc_id, retrieval_query, k=k2)
        if more:
            return _regenerate_and_apply(_dedupe_keep_order(more), "increase_k")
        return False

    def _heal_rerank():
        if not passages:
            return False
        ranked = _rerank_with_crossencoder(retrieval_query, passages, keep=8)
        if ranked and ranked != passages:
            return _regenerate_and_apply(ranked, "rerank")
        return False

    def _heal_tighten_prompt():
        if not passages:
            return False
        return _regenerate_and_apply(passages[:2], "tighten_prompt")

    def _heal_reindex():
        if row.get("anomaly_type") != "retrieval_drift":
            return False

        pdf_path = _pdf_path_for_doc(doc_id)
        if not os.path.exists(pdf_path):
            return False

        build_index_for_pdf(doc_id, pdf_path)
        refreshed = search_doc(doc_id, retrieval_query, k=min(12, max(k, 8) + 4))

        if refreshed:
            return _regenerate_and_apply(_dedupe_keep_order(refreshed), "reindex")
        return False

    def _heal_switch_retriever():
        if row.get("anomaly_type") not in ["retrieval_drift", "coverage_drop"]:
            return False
        return _heal_rerank() if _HAS_RERANK else _heal_increase_k()

    def _heal_fallback_llm():
        if row.get("anomaly_type") not in ["cost_overrun", "trust_degradation"]:
            return False
        return _regenerate_and_apply(passages[:5], "fallback_llm") if passages else False

    def _heal_scale_out():
        if row.get("anomaly_type") != "latency_spike":
            return False
        row["healing_action"] = (
            row["healing_action"] + ">" if row["healing_action"] else ""
        ) + "scale_out_simulated"
        row["status_after_heal"] = "healthy"
        return True

    def _heal_shrink_context():
        if not passages:
            return False
        return _regenerate_and_apply(passages[:2], "shrink_context")

    thresholds = {
        "coverage_min": settings.COVERAGE_MIN,
        "faithfulness_min": settings.FAITHFULNESS_MIN,
        "cost_max": settings.COST_MAX,
        "hallucination_max": getattr(settings, "HALLUCINATION_MAX", 0.20),
        "semantic_drift_max": getattr(settings, "SEMANTIC_DRIFT_MAX", 0.10),
        "latency_window_min": getattr(settings, "LATENCY_WINDOW_MIN", 15),
        "latency_spike_factor": getattr(settings, "LATENCY_SPIKE_FACTOR", 1.50),
        "governance_min": getattr(settings, "GOVERNANCE_MIN", 55),
    }
    print("HALLUCINATION_MAX =", thresholds["hallucination_max"])
    row.update(anomaly.detect(row, stats, thresholds))

    if row.get("anomaly_detected"):
        row["ts_detection"] = datetime.now(timezone.utc)
        before_heal = dict(row)

        callbacks = {
            "increase_k_cb": _heal_increase_k,
            "tighten_prompt_cb": _heal_tighten_prompt,
            "fallback_llm_cb": _heal_fallback_llm,
            "scale_out_cb": _heal_scale_out,
            "shrink_context_cb": _heal_shrink_context,
            "reindex_cb": _heal_reindex,
            "switch_retriever_cb": _heal_switch_retriever,
        }

        result = healing_agent.heal(row, callbacks)

        if result:
            selected_action = result.get("healing_action", "")
            if selected_action and selected_action not in row.get("healing_action", ""):
                row["healing_action"] = selected_action

            row["reward"] = result.get("reward", 0.0)
            row["status_after_heal"] = result.get(
                "status_after_heal",
                row.get("status_after_heal", "")
            )

        row["ts_recovery_end"] = datetime.now(timezone.utc)
        row["mttr_s"] = (row["ts_recovery_end"] - row["ts_detection"]).total_seconds()
        row["recovery_efficiency"] = telemetry.compute_recovery_efficiency(before_heal, row)

    else:
        row["reward"] = 0.0
        row["recovery_efficiency"] = 0.0

    logger.log(row)

    if not passages:
        learning.add_failure(q, answer, reason="no_retrieval")
    elif row["faithfulness"] < 0.50:
        learning.add_failure(q, answer, reason="low_faithfulness")

    if row.get("healing_action"):
        learning.add_verified_qa(q, answer)

    metrics = {
        "latency_ms": row["latency_ms"],
        "coverage_at_k": row["coverage_at_k"],
        "faithfulness": row["faithfulness"],
        "hallucination_rate": row["hallucination_rate"],
        "semantic_drift": row["semantic_drift"],
        "governance_score": row["governance_score"],
        "recovery_efficiency": row.get("recovery_efficiency", 0.0),
        "reward": row.get("reward", 0.0),
        "retriever_type": row["retriever_type"],
        "retrieval_query": row["retrieval_query"],
        "anomaly_detected": row.get("anomaly_detected", False),
        "anomaly_type": row.get("anomaly_type", "—"),
        "healing_action": row.get("healing_action", ""),
        "status_after_heal": row.get("status_after_heal", ""),
    }

    if healed_from is not None:
        metrics["healed_from"] = healed_from

    return {
        "answer": answer,
        "passages": passages[:5] if passages else [],
        "metrics": metrics,
    }