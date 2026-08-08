# app/rag/pipeline.py
"""
Enhanced Self-Healing RAGOps Pipeline
-------------------------------------
- Adds clean text extraction (removes uni000 glyphs)
- Includes passage metadata for frontend visualization
- Supports MMR reranking and healing functions
- Maintains local embedding and retriever integration
"""

import os
import re
import time
import json
import numpy as np
from typing import List, Dict, Tuple, Callable, Optional
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

# Internal imports
from .generator import generate_answer
from .retriever import VectorRetriever

# ---------- Shared embedder ----------
_local_model = SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# 🧹 Text Cleaning
# ============================================================
GLYPH_PAT = re.compile(r"uni[0-9A-Fa-f]{4,6}|/uni[0-9A-Fa-f]{4,6}")
MULTI_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Remove PDF glyph artifacts and extra spaces."""
    text = GLYPH_PAT.sub("", text)
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = MULTI_WS.sub(" ", text)
    return text.strip()


# ============================================================
# 🔢 Embeddings
# ============================================================
def embed_texts(texts: List[str] | str, model: str | None = None) -> np.ndarray:
    """Compute L2-normalized embeddings locally."""
    if isinstance(texts, str):
        texts = [texts]
    arr = np.array(_local_model.encode(texts, convert_to_numpy=True))
    arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)
    return arr.astype("float32")


# ============================================================
# 🔁 MMR Reranking
# ============================================================
def _mmr_rerank(
    query: str,
    passages: List[Dict],
    embed_fn: Callable[[List[str]], np.ndarray],
    top_n: int = 8,
    lambda_div: float = 0.35,
) -> List[Dict]:
    """Maximal Marginal Relevance reranking for diverse yet relevant results."""
    if not passages:
        return []

    cand_texts = [p["text"] for p in passages]
    P = embed_fn(cand_texts)
    q = embed_fn([query])[0:1]
    sim_to_q = (P @ q.T).flatten()

    selected = []
    candidates = list(range(len(passages)))

    while candidates and len(selected) < min(top_n, len(passages)):
        best_i, best_score = None, -1e9
        for i in candidates:
            diversity_penalty = 0.0 if not selected else float(np.max(P[selected] @ P[i].T))
            score = lambda_div * sim_to_q[i] - (1 - lambda_div) * diversity_penalty
            if score > best_score:
                best_score, best_i = score, i
        selected.append(best_i)
        candidates.remove(best_i)

    return [passages[i] for i in selected]


# ============================================================
# 🧠 RAG Pipeline with Healing
# ============================================================
class RAGPipeline:
    def __init__(self, corpus_path: str = "app/data/corpus.json", k: int = 5):
        self.k = k
        self.max_ctx = 3
        self.retriever = VectorRetriever(corpus_path)
        self.corpus_path = corpus_path

    # ========================================================
    # 🔍 QUERY EXECUTION
    # ========================================================
    def run(self, query: str, restrict_to: Optional[str] = None) -> Tuple[str, List[Dict], int, int, float]:
        """Retrieve → Generate → Return cleaned structured output."""
        t0 = time.time()
        try:
            passages = self.retriever.search(query, k=self.k, restrict_to=restrict_to)

            # Clean text and add snippet metadata
            for p in passages:
                p["text"] = clean_text(p.get("text", ""))
                snippet = p["text"][:300] + "…" if len(p["text"]) > 300 else p["text"]
                p["snippet"] = snippet
                p.setdefault("title", os.path.basename(p.get("doc_id", "document")))
                p.setdefault("page", p.get("page", "?"))
                p.setdefault("source_url", p.get("source_url", None))

            # Generate LLM answer
            answer, tokens_in, tokens_out = generate_answer(query, passages[:self.max_ctx])

        except Exception as e:
            print(f"[RAGPipeline] ❌ Error: {e}")
            raise

        latency_ms = (time.time() - t0) * 1000.0
        return answer, passages, tokens_in, tokens_out, latency_ms

    # ========================================================
    # 📄 INDEX PDF
    # ========================================================
    def index_pdf(self, pdf_path: str, doc_id: str):
        """Extracts text, cleans it, chunks, embeds, and indexes."""
        reader = PdfReader(pdf_path)
        raw_text = "\n".join(clean_text(page.extract_text() or "") for page in reader.pages)
        if not raw_text.strip():
            raise ValueError(f"No extractable text found in {pdf_path}")

        chunk_size, overlap = 800, 100
        chunks, start = [], 0
        while start < len(raw_text):
            end = min(len(raw_text), start + chunk_size)
            chunk = raw_text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += chunk_size - overlap

        self.retriever.add_to_index(chunks, doc_id)
        print(f"[Index] ✅ Indexed {len(chunks)} chunks for {doc_id}")
        return [{"id": f"{doc_id}_{i}", "text": c} for i, c in enumerate(chunks)]

    # ========================================================
    # 🩺 HEALING FUNCTIONS
    # ========================================================
    def reindex(self):
        print("[Healing] 🔁 Rebuilding retriever index")
        self.retriever.rebuild_index()

    def increase_k(self):
        old_k = self.k
        self.k = min(15, self.k + 3)
        print(f"[Healing] 📈 Increased k from {old_k} → {self.k}")

    def switch_retriever(self):
        old_k = self.k
        self.k = 7 if self.k < 7 else 5
        print(f"[Healing] 🔄 Switched retriever mode (k={old_k} → {self.k})")

    def tighten_prompt(self):
        old_ctx = self.max_ctx
        self.max_ctx = max(1, self.max_ctx - 1)
        print(f"[Healing] ✂️ Tightened prompt context ({old_ctx} → {self.max_ctx})")

    def fallback_llm(self):
        print("[Healing] 🤖 Switching to fallback model (Groq/OpenAI alt)")

    def scale_out(self, n: int = 2):
        print(f"[Healing] ⚙️ Scale-out triggered (simulated, n={n})")

    def shrink_context(self, tokens: int = 800):
        old_ctx = self.max_ctx
        self.max_ctx = 2
        print(f"[Healing] 🧠 Shrunk context ({old_ctx} → {self.max_ctx})")

    # ========================================================
    # 🔄 HEAL COVERAGE DROP
    # ========================================================
    def heal_coverage_drop(
        self,
        query: str,
        min_k: int = 7,
        max_k: int = 15,
        use_mmr: bool = True,
        mmr_top_n: int = 8,
        mmr_lambda: float = 0.35,
        new_ctx: int = 5,
    ) -> Tuple[str, List[Dict], int, int, float]:
        """Heal coverage issues by increasing k and reranking."""
        t0 = time.time()
        k_try = min(max(min_k, self.k + 2), max_k)

        try:
            raw = self.retriever.search(query, k=k_try)
        except Exception as e:
            print(f"[Healing] ❌ Retrieval error: {e}")
            return "", [], 0, 0, 0.0

        passages = (
            _mmr_rerank(query, raw, embed_fn=lambda x: embed_texts(x), top_n=mmr_top_n, lambda_div=mmr_lambda)
            if use_mmr else raw
        )

        for p in passages:
            p["text"] = clean_text(p.get("text", ""))
            p["snippet"] = p["text"][:300] + "…" if len(p["text"]) > 300 else p["text"]

        ctx = max(self.max_ctx, new_ctx)
        answer, tokens_in, tokens_out = generate_answer(query, passages[:ctx])
        latency_ms = (time.time() - t0) * 1000.0

        self.k, self.max_ctx = k_try, ctx
        print(f"[Healing] ✅ Coverage healed: k={self.k}, ctx={self.max_ctx}")
        return answer, passages, tokens_in, tokens_out, latency_ms
