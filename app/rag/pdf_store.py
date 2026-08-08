# app/rag/pdf_store.py
import os
import json
import time
from typing import List, Dict, Tuple
from pydantic import BaseModel
from pypdf import PdfReader

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Reuse a small local model
_model = SentenceTransformer("all-MiniLM-L6-v2")

DATA_DIR = "app/data"
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
NS_DIR = os.path.join(DATA_DIR, "ns")  # namespace: one FAISS index per PDF
META_PATH = os.path.join(NS_DIR, "meta.json")

os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(NS_DIR, exist_ok=True)

def _embed(texts: List[str]) -> np.ndarray:
    arr = np.array(_model.encode(texts, convert_to_numpy=True))
    arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)
    return arr.astype("float32")

def _chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> List[str]:
    # Simple paragraph + sliding window chunking
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    merged = " ".join(paras)
    out = []
    i = 0
    n = len(merged)
    while i < n:
        out.append(merged[i:i+chunk_size])
        i += max(1, chunk_size - overlap)
    return out

def _load_meta() -> Dict[str, Dict]:
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def _save_meta(meta: Dict[str, Dict]) -> None:
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

def list_docs() -> List[Dict]:
    meta = _load_meta()
    items = []
    for doc_id, m in meta.items():
        items.append({"doc_id": doc_id, "chunks": m.get("chunks", 0)})
    return items

def _index_paths(doc_id: str) -> Tuple[str, str]:
    idx_path = os.path.join(NS_DIR, f"{doc_id}.index")
    txt_path = os.path.join(NS_DIR, f"{doc_id}.jsonl")
    return idx_path, txt_path

def build_index_for_pdf(doc_id: str, pdf_path: str) -> Dict:
    # Extract text
    reader = PdfReader(pdf_path)
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    raw_text = "\n".join(pages).strip()
    if not raw_text:
        raise ValueError("No text could be extracted from the PDF.")

    # Chunk + embed
    chunks = _chunk_text(raw_text)
    if not chunks:
        raise ValueError("No chunks produced from PDF.")
    embs = _embed(chunks)

    # Build FAISS (inner product over normalized vectors = cosine)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    idx_path, txt_path = _index_paths(doc_id)
    faiss.write_index(index, idx_path)

    # Save chunks as JSONL
    with open(txt_path, "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            f.write(json.dumps({"id": i, "text": c}, ensure_ascii=False) + "\n")

    # Persist meta
    meta = _load_meta()
    meta[doc_id] = {"chunks": len(chunks), "pdf_path": pdf_path}
    _save_meta(meta)

    return {"doc_id": doc_id, "chunks": len(chunks)}

def _load_doc_store(doc_id: str):
    idx_path, txt_path = _index_paths(doc_id)
    if not (os.path.exists(idx_path) and os.path.exists(txt_path)):
        raise FileNotFoundError("Index or text store missing for doc_id")
    index = faiss.read_index(idx_path)
    chunks = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return index, chunks

def search_doc(doc_id: str, query: str, k: int = 5) -> List[Dict]:
    index, chunks = _load_doc_store(doc_id)
    q = _embed([query])
    scores, idxs = index.search(q, k)
    results = []
    for i, idx in enumerate(idxs[0]):
        if 0 <= idx < len(chunks):
            item = chunks[idx]
            results.append({"id": item["id"], "text": item["text"], "score": float(scores[0][i])})
    return results
