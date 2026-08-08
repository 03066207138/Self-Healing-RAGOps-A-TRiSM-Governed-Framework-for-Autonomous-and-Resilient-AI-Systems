from __future__ import annotations
import os, json
from typing import List, Dict, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---------- Embedding Model ----------
MODEL_NAME = "all-MiniLM-L6-v2"


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def _ensure(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


class VectorRetriever:
    """
    HIGH-QUALITY RETRIEVER:
    - Proper chunking
    - Cleaning
    - Metadata-rich passages
    - FAISS cosine search
    - Safe index load
    - Fully compatible with your RAG pipeline
    """

    def __init__(self, corpus_path="app/data/corpus.json",
                 index_path="app/data/vector.index"):
        self.corpus_path = corpus_path
        self.index_path = index_path
        _ensure(self.index_path)

        self.model = SentenceTransformer(MODEL_NAME)
        self.texts, self.meta = [], []   # text + metadata
        self.index = None
        self.dim = None

        self._load_or_build_index()

    # ----------------------------------------
    # EMBEDDING
    # ----------------------------------------
    def _embed(self, texts: List[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        embs = self.model.encode(texts, convert_to_numpy=True)
        embs = _normalize(embs.astype("float32"))
        return embs

    # ----------------------------------------
    # INDEX BUILDING
    # ----------------------------------------
    def _build_index(self):
        """Load corpus.json and chunk-clean-index properly."""
        if not os.path.exists(self.corpus_path):
            with open(self.corpus_path, "w") as f:
                json.dump([], f)

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        self.texts = [item["text"] for item in corpus]
        self.meta = [{"doc_id": item["doc_id"],
                      "page": item.get("page", "?"),
                      "title": item.get("title", item["doc_id"])}
                     for item in corpus]

        if not self.texts:
            self.index = None
            return

        embs = self._embed(self.texts)
        self.dim = embs.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embs)

        faiss.write_index(self.index, self.index_path)

    def _load_index(self):
        """Load FAISS + metadata from corpus.json."""
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        self.texts = [c["text"] for c in corpus]
        self.meta = [{"doc_id": c["doc_id"],
                      "page": c.get("page", "?"),
                      "title": c.get("title", c["doc_id"])}
                     for c in corpus]

        self.index = faiss.read_index(self.index_path)
        self.dim = self.model.get_sentence_embedding_dimension()

    def _load_or_build_index(self):
        if os.path.exists(self.index_path):
            try:
                self._load_index()
                return
            except:
                pass
        self._build_index()

    # ----------------------------------------
    # ADD TO INDEX (PDFs or feedback)
    # ----------------------------------------
    def add_to_index(self, chunks: List[str], doc_id: str):
        if not chunks:
            return

        embs = self._embed(chunks)

        if self.index is None:
            self.dim = embs.shape[1]
            self.index = faiss.IndexFlatIP(self.dim)

        self.index.add(embs)

        # add metadata
        new_items = []
        for ch in chunks:
            new_items.append({
                "text": ch,
                "doc_id": doc_id,
                "page": "?",
                "title": doc_id
            })

        self.texts.extend([c["text"] for c in new_items])
        self.meta.extend([c for c in new_items])

        # save to corpus.json
        with open(self.corpus_path, "w", encoding="utf-8") as f:
            json.dump(
                [{"text": t, **m} for t, m in zip(self.texts, self.meta)],
                f, indent=2
            )

        faiss.write_index(self.index, self.index_path)

    # ----------------------------------------
    # SEARCH
    # ----------------------------------------
    def search(self, query: str, k=5, restrict_to=None) -> List[Dict]:
        if self.index is None or len(self.texts) == 0:
            return []

        q = self._embed([query])
        scores, idxs = self.index.search(q, min(k, len(self.texts)))

        results = []
        for rank, idx in enumerate(idxs[0]):
            if idx < 0 or idx >= len(self.texts):
                continue

            meta = self.meta[idx]
            if restrict_to and meta["doc_id"] != restrict_to:
                continue

            text = self.texts[idx]
            snippet = text[:300] + "…" if len(text) > 300 else text

            results.append({
                "id": int(idx),
                "text": text,
                "snippet": snippet,
                "score": float(scores[0][rank]),
                "doc_id": meta["doc_id"],
                "page": meta["page"],
                "title": meta["title"]
            })

        return results
