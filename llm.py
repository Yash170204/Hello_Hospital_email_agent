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
# JSON Vector Store Connection
# ---------------------------------------------------------------------------
VECTOR_STORE_FILE: Path = Path(__file__).resolve().parent / "vector_store.json"
EMBEDDING_MODEL: str = "gemini-embedding-2"

# Top‑K chunks to retrieve for context
TOP_K: int = 3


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


# ---------------------------------------------------------------------------
# RAG retrieval
# ---------------------------------------------------------------------------

def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Calculate the dot product (cosine similarity since Gemini embeddings are normalized)."""
    return sum(a * b for a, b in zip(vec_a, vec_b))


def _retrieve_context(email_body: str, store_data: List[dict]) -> List[str]:
    """Embed the incoming email and retrieve the top‑K relevant KB chunks.

    Parameters
    ----------
    email_body : str
        The plain‑text body of the customer's support email.
    store_data : list[dict]
        The loaded vector store records.

    Returns
    -------
    list[str]
        Up to ``TOP_K`` document strings ranked by semantic similarity.
    """
    if client is None:
        return []

    # Generate an embedding for the query email
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=email_body,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    query_embedding: List[float] = response.embeddings[0].values

    # Calculate similarity for each chunk in the vector store
    scored_chunks = []
    for record in store_data:
        similarity = _cosine_similarity(query_embedding, record["embedding"])
        scored_chunks.append((similarity, record["text"]))

    # Sort descending by similarity score
    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    # Select top K chunks
    top_chunks = [text for _, text in scored_chunks[:TOP_K]]

    print(f"[LLM] 🔍  Retrieved {len(top_chunks)} context chunk(s) from KB.")
    for i, doc in enumerate(top_chunks, 1):
        # Print a short preview for debugging
        preview: str = doc[:80].replace("\n", " ")
        print(f"       ├─ Chunk {i}: {preview}…")

    return top_chunks


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE: str = """\
You are a helpful, professional customer‑support agent for **HelloHospital**, \
a multi‑specialty healthcare facility.

Your task is to draft a polite, accurate reply to the patient's email below.

## RULES
1. ONLY use information from the FACT SHEET provided below.  Do NOT invent \
   any phone numbers, policies, or procedures.
2. If the FACT SHEET does not contain enough information to answer the \
   patient's question, say: "I will escalate this to a specialist team \
   member who can help you further."
3. Keep the tone warm, empathetic, and concise.
4. Do NOT include any greeting — start directly with the answer.

## FACT SHEET (retrieved from HelloHospital knowledge base)
{context}
"""


def _build_prompt(context_chunks: List[str]) -> str:
    """Inject retrieved KB chunks into the system prompt template.

    Parameters
    ----------
    context_chunks : list[str]
        The retrieved text chunks.

    Returns
    -------
    str
        A fully constructed system prompt with the FACT SHEET populated.
    """
    # Number each chunk for clarity inside the prompt
    numbered: str = "\n\n".join(
        f"**[{i}]** {chunk}" for i, chunk in enumerate(context_chunks, 1)
    )
    return SYSTEM_PROMPT_TEMPLATE.format(context=numbered)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_llm_draft(email_body: str) -> str:
    """Generate an AI draft reply for a given email body using RAG.

    Pipeline
    --------
    1. Connect to the JSON vector store.
    2. Embed the incoming ``email_body`` and retrieve the top‑3 relevant
       chunks from the vector store.
    3. Build a system prompt with those chunks as a FACT SHEET.
    4. Call Gemini ``gemini-2.5-flash`` to generate a draft reply.

    Falls back to a static placeholder if the API key is missing or if
    the vector store is unavailable.

    Parameters
    ----------
    email_body : str
        The plain‑text body of the incoming support email.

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

    # --- Step 1: Retrieve context from JSON vector store ---
    store_data = _get_vector_store()
    if store_data is None or len(store_data) == 0:
        print("[LLM] ⚠️  No KB data available — generating without context.")
        context_chunks: List[str] = []
    else:
        context_chunks = _retrieve_context(email_body, store_data)

    # --- Step 2: Build the system prompt ---
    if context_chunks:
        system_prompt: str = _build_prompt(context_chunks)
    else:
        system_prompt = (
            "You are a helpful support agent for HelloHospital. "
            "Answer the patient's email politely and concisely."
        )

    # --- Step 3: Call Gemini ---
    print("[LLM] 🤖  Calling Gemini gemini-2.5-flash …")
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
