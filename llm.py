"""
llm.py — RAG‑powered draft generation for HelloHospital HITL Agent.

Retrieves relevant context from a local JSON vector store, injects it as
a strict "FACT SHEET" into a system prompt, and calls Google Gemini
``gemini-2.5-flash`` to generate a professional support reply.

Prerequisites:
    1. Run ``python build_kb.py`` at least once to populate the vector store.
    2. Set ``GEMINI_API_KEY`` in ``.env``.
    3. pip install google-genai python-dotenv
"""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from typing import List

# Force UTF-8 stdout/stderr to prevent UnicodeEncodeError on Windows terminals
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
load_dotenv()

from google import genai              # noqa: E402
from google.genai import types        # noqa: E402

# Gemini API key
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
client: genai.Client | None = None

if not GEMINI_API_KEY:
    print(
        "⚠️  [LLM] GEMINI_API_KEY is not set — "
        "generate_llm_draft() will return a fallback placeholder."
    )
else:
    client = genai.Client(api_key=GEMINI_API_KEY)

# ---------------------------------------------------------------------------
# Paths and Models Configuration
# ---------------------------------------------------------------------------
VECTOR_STORE_FILE: Path = Path(__file__).resolve().parent / "vector_store.json"
FAQ_CACHE_FILE: Path = Path(__file__).resolve().parent / "faq_cache.json"
EMBEDDING_MODEL: str = "gemini-embedding-2"

# Top‑K chunks to retrieve for context
TOP_K: int = 3


# ---------------------------------------------------------------------------
# Storage Helpers
# ---------------------------------------------------------------------------

def _get_vector_store() -> List[dict] | None:
    """Load the JSON vector store from disk.

    Returns ``None`` (with a warning) if the store file doesn't
    exist yet — this lets the agent degrade gracefully instead of crashing.
    """
    if not VECTOR_STORE_FILE.exists():
        print(f"[LLM] ⚠️  Vector store file '{VECTOR_STORE_FILE.name}' not found.")
        return None
    try:
        with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            print(f"[LLM] 📚  Loaded JSON vector store ({len(data)} docs).")
            return data
    except Exception as exc:
        print(f"[LLM] ⚠️  Could not load vector store file: {exc}")
        return None


def _load_faq_cache() -> List[dict]:
    """Load the semantic FAQ cache from a local JSON file.

    Returns an empty list if the cache file doesn't exist yet.
    """
    if not FAQ_CACHE_FILE.exists():
        return []
    try:
        with open(FAQ_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data
    except Exception as exc:
        print(f"[LLM] ⚠️  Could not load FAQ cache: {exc}")
        return []


def _save_faq_cache(cache_data: List[dict]) -> None:
    """Save the semantic FAQ cache data to a local JSON file."""
    try:
        with open(FAQ_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f"[LLM] ⚠️  Could not save FAQ cache: {exc}")


def add_to_faq_cache(query_text: str, reply_text: str, personality: str) -> None:
    """Embed the query and append the query-reply pair to the FAQ cache.

    Called when support staff approves and sends a message, allowing the
    system to learn from staff corrections.
    """
    if client is None:
        return
    try:
        # Generate embedding for the query email
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query_text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        embedding: List[float] = response.embeddings[0].values

        cache_data = _load_faq_cache()
        cache_data.append({
            "query": query_text,
            "reply": reply_text,
            "embedding": embedding,
            "personality": personality
        })
        _save_faq_cache(cache_data)
        print(f"[LLM] 💾  Successfully added query/reply transaction to FAQ cache.")
    except Exception as exc:
        print(f"[LLM] ⚠️  Failed to add transaction to FAQ cache: {exc}")


# ---------------------------------------------------------------------------
# Cosine Similarity check
# ---------------------------------------------------------------------------

def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Calculate the dot product (equivalent to cosine similarity since embeddings are normalized)."""
    return sum(a * b for a, b in zip(vec_a, vec_b))


# ---------------------------------------------------------------------------
# Prompt Construction and Tone Rules
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE: str = """\
You are a helpful, professional customer‑support agent for **HelloHospital**, \
a clinic management application designed specifically for Indian doctors.

Your task is to draft a polite, accurate reply to the patient's/doctor's email below.

## TONE AND STYLE RULES
{personality_rules}

## GENERAL RULES
1. ONLY use information from the FACT SHEET provided below.  Do NOT invent \
   any phone numbers, policies, procedures, or statistics not directly mentioned.
2. If the FACT SHEET does not contain enough information to answer the \
   sender's question, say: "I will escalate this to a specialist team \
   member who can help you further."
3. Keep the tone warm, empathetic, and concise.
4. You MUST include a standard email structure: start with a professional greeting (e.g., "Dear Customer," or "Hello,") and conclude with a professional sign-off (e.g., "Best regards,\nHelloHospital Support Team").

## FACT SHEET (retrieved from HelloHospital knowledge base)
{context}
"""


def _get_personality_instructions(personality: str) -> str:
    """Get formatting and tone instructions for the system prompt based on chosen personality."""
    if personality == "Empathetic & Warm":
        return (
            "Your tone must be deeply empathetic, warm, caring, and supportive. "
            "Acknowledge any customer distress, use gentle words, and show genuine concern."
        )
    elif personality == "Short & Direct":
        return (
            "Your tone must be brief, direct, and straight-to-the-point. "
            "Avoid excessive pleasantries. Deliver the answer clearly in 2-3 sentences max."
        )
    else:  # "Formal & Professional"
        return (
            "Your tone must be highly formal, polite, structured, and professional. "
            "Use standard business communications etiquette. Be objective, precise, and polite."
        )


def _build_prompt(context_chunks: List[str], personality_rules: str) -> str:
    """Inject retrieved KB chunks and personality rules into the system prompt template."""
    # Number each chunk for clarity inside the prompt
    numbered: str = "\n\n".join(
        f"**[{i}]** {chunk}" for i, chunk in enumerate(context_chunks, 1)
    )
    return SYSTEM_PROMPT_TEMPLATE.format(personality_rules=personality_rules, context=numbered)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_llm_draft(email_body: str, personality: str = "Formal & Professional") -> str:
    """Generate an AI draft reply for a given email body using RAG and FAQ caching.

    Pipeline
    --------
    1. Embed the query email.
    2. Check the local FAQ cache for matches with > 0.92 similarity.
    3. If found, bypass generation and return the cached response immediately.
    4. If not found, retrieve top chunks from the JSON vector store.
    5. Call Gemini to generate a response, shaping it based on the selected personality.

    Falls back to a static placeholder if the API key is missing or if
    the vector store is unavailable.

    Parameters
    ----------
    email_body : str
        The plain‑text body of the incoming support email.
    personality : str
        The tone profile to shape the response (e.g. 'Formal & Professional').

    Returns
    -------
    str
        A draft reply suitable for human review before sending.
    """
    # --- Guard: no API key → return placeholder ---
    if not GEMINI_API_KEY:
        return (
            "[AUTO‑DRAFT] Thank you for contacting HelloHospital support. "
            "We have received your message and a team member will review it "
            "shortly. — (Placeholder: GEMINI_API_KEY not configured.)"
        )

    if client is None:
        return "[AUTO-DRAFT] Client not initialized."

    # --- Step 1: Embed the incoming email body ---
    try:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=email_body,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        query_embedding: List[float] = response.embeddings[0].values
    except Exception as exc:
        print(f"[LLM] ⚠️  Failed to generate query embedding: {exc}")
        return f"[AUTO-DRAFT] Embedding failed: {exc}"

    # --- Step 2: Check FAQ Cache (Semantic lookup) ---
    faq_cache = _load_faq_cache()
    best_score = -1.0
    best_reply = None

    for entry in faq_cache:
        # Match only if the cached entry's personality matches the requested personality
        if entry.get("personality") == personality:
            sim = _cosine_similarity(query_embedding, entry["embedding"])
            if sim > best_score:
                best_score = sim
                best_reply = entry["reply"]

    if best_score > 0.92:
        print(f"[LLM] ⚡ FAQ Cache Hit! (score: {best_score:.4f}). Saved 100% of generation tokens.")
        return best_reply

    print(f"[LLM] 🔍  FAQ Cache Miss (best score: {best_score:.4f}). Proceeding to RAG.")

    # --- Step 3: Retrieve context from JSON vector store ---
    store_data = _get_vector_store()
    if store_data is None or len(store_data) == 0:
        print("[LLM] ⚠️  No KB data available — generating without context.")
        context_chunks: List[str] = []
    else:
        # Re-use query_embedding to rank chunk similarities
        scored_chunks = []
        for record in store_data:
            similarity = _cosine_similarity(query_embedding, record["embedding"])
            scored_chunks.append((similarity, record["text"]))
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        context_chunks = [text for _, text in scored_chunks[:TOP_K]]

        print(f"[LLM] 🔍  Retrieved {len(context_chunks)} context chunk(s) from KB.")
        for i, doc in enumerate(context_chunks, 1):
            preview: str = doc[:80].replace("\n", " ")
            print(f"       ├─ Chunk {i}: {preview}…")

    # --- Step 4: Build the system prompt with personality rules ---
    personality_rules = _get_personality_instructions(personality)
    if context_chunks:
        system_prompt = _build_prompt(context_chunks, personality_rules)
    else:
        system_prompt = (
            "You are a helpful support agent for HelloHospital. "
            f"Tone/Style rules: {personality_rules}\n"
            "Answer the patient's email politely and concisely."
        )

    # --- Step 5: Call Gemini ---
    print(f"[LLM] 🤖  Calling Gemini gemini-2.5-flash with personality: {personality} …")
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=email_body,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt
            )
        )
        draft: str = response.text
        print(f"[LLM] ✅  Draft generated ({len(draft)} chars).")
        return draft
    except Exception as exc:
        print(f"[LLM] ⚠️  Failed to generate draft: {exc}")
        return f"[AUTO-DRAFT] Generation failed: {exc}"
