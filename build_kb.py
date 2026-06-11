"""
build_kb.py — Knowledge‑base builder for HelloHospital RAG pipeline.

Iterates through a directory of documents (docs/), extracts text from
supported formats (.txt, .pdf, .docx), splits it into paragraph‑level chunks,
generates vector embeddings via the Google Gemini Embedding API, and stores
everything in a local JSON vector store (vector_store.json).

Usage:
    python build_kb.py          # one‑time build (or re‑run to refresh)

Prerequisites:
    pip install google-genai python-dotenv pypdf python-docx
"""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from typing import List
import pypdf
import docx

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

# Gemini API key — required for embedding generation
GEMINI_API_KEY: str | None = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    sys.exit(
        "❌  GEMINI_API_KEY is not set.  "
        "Add it to your .env file and try again."
    )
client = genai.Client(api_key=GEMINI_API_KEY)

# Paths
VECTOR_STORE_FILE: Path = Path(__file__).resolve().parent / "vector_store.json"

# Embedding model
EMBEDDING_MODEL: str = "gemini-embedding-2"


# ---------------------------------------------------------------------------
# Document Text Extraction
# ---------------------------------------------------------------------------

def extract_text_from_file(filepath: Path) -> str:
    """Extract text from a file based on its extension (.txt, .pdf, .docx)."""
    ext = filepath.suffix.lower()
    
    if ext == ".txt":
        return filepath.read_text(encoding="utf-8", errors="ignore")
        
    elif ext == ".pdf":
        text_parts = []
        with open(filepath, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n".join(text_parts)
        
    elif ext == ".docx":
        doc = docx.Document(filepath)
        return "\n".join([p.text for p in doc.paragraphs if p.text])
        
    else:
        raise ValueError(f"Unsupported file format: {ext}")


def load_all_documents(docs_dir: Path) -> List[str]:
    """Iterate through all files in the directory and extract chunks.

    Parameters
    ----------
    docs_dir : Path
        Path to the directory containing files to index.

    Returns
    -------
    list[str]
        A combined list of text chunks from all supported files.
    """
    if not docs_dir.exists():
        print(f"[KB] ⚠️  Documents directory '{docs_dir.name}' does not exist.")
        return []

    all_chunks: List[str] = []
    
    # Sort files to ensure deterministic indexing order
    for file_path in sorted(docs_dir.iterdir()):
        if file_path.is_dir() or file_path.name.startswith("."):
            continue
            
        try:
            text = extract_text_from_file(file_path)
            if not text.strip():
                print(f"[KB] ⚠️  Skipped empty file: {file_path.name}")
                continue
                
            # Split text on double newlines (paragraphs)
            file_chunks = [
                chunk.strip()
                for chunk in text.split("\n\n")
                if chunk.strip()
            ]
            
            if file_chunks:
                all_chunks.extend(file_chunks)
                print(f"[KB] 📄  Loaded {file_path.name} — extracted {len(file_chunks)} chunk(s).")
                
        except Exception as exc:
            print(f"[KB] ⚠️  Failed to load {file_path.name}: {exc}")
            
    return all_chunks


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
# JSON Vector Store Builder
# ---------------------------------------------------------------------------

def build_store(chunks: List[str], embeddings: List[List[float]]) -> None:
    """Save chunks and pre-computed embeddings to a local JSON file.

    Parameters
    ----------
    chunks : list[str]
        The text chunks to store as documents.
    embeddings : list[list[float]]
        Pre‑computed embedding vectors, one per chunk.
    """
    store_data = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        store_data.append({
            "id": f"chunk_{i}",
            "text": chunk,
            "embedding": embedding
        })

    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(store_data, f, indent=2, ensure_ascii=False)

    print(
        f"[KB] ✅  Vector store saved to '{VECTOR_STORE_FILE.name}' with "
        f"{len(store_data)} document(s)."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """End‑to‑end pipeline: load → chunk → embed → store."""
    print("=" * 60)
    print("  HelloHospital — Knowledge Base Builder (RAG)")
    print("=" * 60)

    docs_dir = Path(__file__).resolve().parent / "docs"
    old_knowledge_file = Path(__file__).resolve().parent / "knowledge.txt"
    
    # Create the docs directory if it doesn't exist
    if not docs_dir.exists():
        docs_dir.mkdir(parents=True, exist_ok=True)
        print(f"[KB] 📂  Created documents directory: '{docs_dir.name}/'")
        
    # Migrate old knowledge.txt to docs/ if it exists and docs/ is empty
    if old_knowledge_file.exists() and not any(docs_dir.iterdir()):
        import shutil
        try:
            shutil.copy(old_knowledge_file, docs_dir / "knowledge.txt")
            print(f"[KB] 📦  Migrated root 'knowledge.txt' to '{docs_dir.name}/knowledge.txt'.")
        except Exception as exc:
            print(f"[KB] ⚠️  Could not migrate knowledge.txt: {exc}")

    chunks: List[str] = load_all_documents(docs_dir)
    if not chunks:
        sys.exit("❌  No text chunks found — is the docs/ directory empty or contains unsupported files?")

    embeddings: List[List[float]] = embed_texts(chunks)
    build_store(chunks, embeddings)

    print("\n[KB] 🎉  Knowledge base is ready for RAG queries!\n")


if __name__ == "__main__":
    main()
