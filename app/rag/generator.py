from typing import List, Dict, Tuple
import os
import re
import traceback

from groq import Groq
from openai import OpenAI

from app.settings import settings


# Decide provider (Groq preferred if key exists)
USE_GROQ = bool(settings.GROQ_API_KEY.strip())


# -------------------------------------------------------------------
# LLM CLIENTS
# -------------------------------------------------------------------
def _make_client():
    """Create LLM client based on availability."""
    if USE_GROQ:
        return Groq(api_key="")
    return OpenAI(api_key=settings.OPENAI_API_KEY, timeout=30.0)


def _choose_model():
    """Choose model from settings or fallback."""
    model = (settings.GEN_MODEL or "").strip()
    if model:
        return model

    if USE_GROQ:
        return "llama-3.1-8b-instant"
    return "gpt-4o-mini"
    

# -------------------------------------------------------------------
# MESSAGE BUILDER
# -------------------------------------------------------------------
def _build_messages(query: str, passages: List[Dict], allow_citations: bool) -> list:
    if allow_citations and passages:
        context = "\n".join([f"[d{p['id']}] {p['text']}" for p in passages])

        sys = (
            "You are an expert academic summarizer. Use ONLY the provided passages. "
            "Cite evidence inline using [d1], [d2]. If info is missing, say you don't know."
        )

        user = (
            f"Question: {query}\n\n"
            f"Passages:\n{context}\n\n"
            f"Rules:\n"
            f"- Only use information from the passages.\n"
            f"- Cite using [dID].\n"
            f"- If uncertain, say 'I don't know based on the given passages.'\n"
        )
    else:
        sys = (
            "You are a helpful assistant with an academic writing style. "
            "Answer concisely using general knowledge. NO citations allowed."
        )

        user = (
            f"Question: {query}\n\n"
            f"Rules:\n"
            f"- Answer clearly.\n"
            f"- Do NOT include citations.\n"
        )

    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]


# -------------------------------------------------------------------
# UTILITIES
# -------------------------------------------------------------------
def _strip_citations(text: str) -> str:
    """Remove [d1] style citations."""
    return re.sub(r"\s*\[(?:d?\d+)\]\s*", " ", text).strip()


def _extractive_fallback(passages: List[Dict], max_items: int = 3) -> str:
    """Fallback if both Groq and OpenAI fail."""
    if not passages:
        return (
            "The LLM could not be reached, and no passages were retrieved. "
            "Please try again."
        )

    lines = [
        "⚠️ The LLM could not generate an answer. Showing the top retrieved evidence instead:\n"
    ]

    for p in passages[:max_items]:
        text = p.get("text", "").strip()
        snippet = (text[:300] + "…") if len(text) > 300 else text
        lines.append(f"- [d{p.get('id', 0)}] {snippet}")

    return "\n".join(lines)


# -------------------------------------------------------------------
# MAIN FUNCTION
# -------------------------------------------------------------------
def generate_answer(
    query: str,
    passages: List[Dict],
    allow_citations: bool = True,
    temperature: float = 0.2,
) -> Tuple[str, int, int]:

    client = _make_client()
    model = _choose_model()
    messages = _build_messages(query, passages, allow_citations)

    print(f"[generator] Provider={'Groq' if USE_GROQ else 'OpenAI'}, model={model}, passages={len(passages)}")

    # Attempt LLM call
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )

        msg = resp.choices[0].message.content or ""

        # Token usage (Groq + OpenAI compatible)
        usage = getattr(resp, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", 0) if usage else 0
        tokens_out = getattr(usage, "completion_tokens", 0) if usage else len(msg.split())

    except Exception as e:
        print("🔥 LLM ERROR:", e)
        traceback.print_exc()

        fallback = _extractive_fallback(passages)
        if not allow_citations:
            fallback = _strip_citations(fallback)
        return fallback, 0, 0

    # Strip citations if disabled
    if not allow_citations:
        msg = _strip_citations(msg)

    return msg, int(tokens_in), int(tokens_out)
