"""
build_kb.py — Knowledge‑base builder for HelloHospital RAG pipeline.

Reads ``knowledge.txt``, splits it into paragraph‑level chunks, generates
vector embeddings via the Google Gemini Embedding API, and stores
everything in a persistent ChromaDB collection.

Usage:
    python build_kb.py          # one‑time build (or re‑run to refresh)

Prerequisites:
    pip install chromadb google-generativeai python-dotenv
"""

from __future__ import annotations

import os
import sys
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

import chromadb                       # noqa: E402
from google import genai              # noqa: E402
from google.genai import types        # noqa: E402

# Gemini API key — required for embedding generation
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    sys.exit(
        "❌  GEMINI_API_KEY is not set.  "
        "Add it to your .env file and try again."
    )
client = genai.Client(api_key=GEMINI_API_KEY)

# Paths
KNOWLEDGE_FILE: Path = Path(__file__).resolve().parent / "knowledge.txt"
CHROMA_DIR: str = str(Path(__file__).resolve().parent / "chroma_db")

# Embedding model
EMBEDDING_MODEL: str = "gemini-embedding-2"

# ChromaDB collection name
COLLECTION_NAME: str = "hellohospital_kb"


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def load_and_chunk(filepath: Path) -> List[str]:
    """Read a text file and split it into chunks on double newlines.

    Each chunk is stripped of leading/trailing whitespace.  Empty chunks
    (e.g. from extra blank lines) are discarded.

    Parameters
    ----------
    filepath : Path
        Absolute path to the knowledge‑base text file.

    Returns
    -------
    list[str]
        Non‑empty text chunks ready for embedding.
    """
    raw_text: str = filepath.read_text(encoding="utf-8")

    # Split on double newlines (paragraph boundaries)
    chunks: List[str] = [
        chunk.strip()
        for chunk in raw_text.split("\n\n")
        if chunk.strip()
    ]

    print(f"[KB] 📄  Loaded {filepath.name} — {len(chunks)} chunk(s) found.")
    return chunks


# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate vector embeddings for a batch of text strings.

    Uses the Google Gemini ``gemini-embedding-2`` model via the
    ``google-genai`` SDK.

    Parameters
    ----------
    texts : list[str]
        The text strings to embed.

    Returns
    -------
    list[list[float]]
        One embedding vector per input text.
    """
    contents_list = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=contents_list,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
    )
    embeddings: List[List[float]] = [emb.values for emb in response.embeddings]
    print(f"[KB] 🔢  Generated {len(embeddings)} embedding(s).")
    return embeddings


# ---------------------------------------------------------------------------
# ChromaDB ingestion
# ---------------------------------------------------------------------------

def build_collection(chunks: List[str], embeddings: List[List[float]]) -> None:
    """Create (or reset) a ChromaDB collection and insert all chunks.

    Parameters
    ----------
    chunks : list[str]
        The text chunks to store as documents.
    embeddings : list[list[float]]
        Pre‑computed embedding vectors, one per chunk.
    """
    client: chromadb.ClientAPI = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete the old collection (if any) so we get a clean rebuild.
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"[KB] 🗑️   Deleted existing collection '{COLLECTION_NAME}'.")
    except ValueError:
        pass  # Collection didn't exist yet — nothing to delete.

    collection = client.create_collection(name=COLLECTION_NAME)

    # ChromaDB requires string IDs for each document.
    ids: List[str] = [f"chunk_{i}" for i in range(len(chunks))]

    # Optional metadata: store the chunk index for traceability.
    metadatas: List[dict] = [{"chunk_index": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(
        f"[KB] ✅  Collection '{COLLECTION_NAME}' built with "
        f"{collection.count()} document(s) in {CHROMA_DIR}."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """End‑to‑end pipeline: load → chunk → embed → store."""
    print("=" * 60)
    print("  HelloHospital — Knowledge Base Builder (RAG)")
    print("=" * 60)

    if not KNOWLEDGE_FILE.exists():
        sys.exit(f"❌  Knowledge file not found: {KNOWLEDGE_FILE}")

    chunks: List[str] = load_and_chunk(KNOWLEDGE_FILE)
    if not chunks:
        sys.exit("❌  No text chunks found — is knowledge.txt empty?")

    embeddings: List[List[float]] = embed_texts(chunks)
    build_collection(chunks, embeddings)

    print("\n[KB] 🎉  Knowledge base is ready for RAG queries!\n")


if __name__ == "__main__":
    main()
