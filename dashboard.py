"""
dashboard.py — Streamlit review & approval UI for HelloHospital HITL Agent.

Phase 2: Provides a clean, non‑technical interface for support staff to
review AI‑generated draft replies, edit them, and send approved responses
via SMTP.  Built for users who are NOT developers.

Usage:
    streamlit run dashboard.py
"""

from __future__ import annotations

import os
import sqlite3
from typing import List

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: load .env FIRST so every os.getenv() call below sees the values.
# ---------------------------------------------------------------------------
load_dotenv()

from db import DB_PATH  # noqa: E402 — imported after load_dotenv()


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def fetch_pending_emails() -> List[sqlite3.Row]:
    """Fetch all emails that are still waiting for human review.

    Returns
    -------
    list[sqlite3.Row]
        Dict‑like rows with columns: id, sender, subject, body, ai_draft, status.
        Ordered oldest‑first so the reviewer works through the queue in FIFO order.
    """
    conn: sqlite3.Connection = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows: List[sqlite3.Row] = conn.execute(
            "SELECT id, sender, subject, body, ai_draft, status "
            "FROM emails "
            "WHERE status = 'Pending' "
            "ORDER BY id ASC;"
        ).fetchall()
        return rows
    finally:
        conn.close()
