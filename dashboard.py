"""
dashboard.py — Streamlit review & approval UI for HelloHospital HITL Agent.

Phase 2: Allows a human reviewer to inspect incoming support emails,
edit AI‑generated draft replies, and approve/send them via SMTP.
"""

from __future__ import annotations

import os
import sqlite3
from typing import List

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: load .env before anything else touches os.getenv
# ---------------------------------------------------------------------------
load_dotenv()

from db import DB_PATH  # noqa: E402 — must import after load_dotenv()


# ---------------------------------------------------------------------------
# Data‑access helpers
# ---------------------------------------------------------------------------
def fetch_pending_emails() -> List[sqlite3.Row]:
    """Return every email row whose status is still 'Pending'.

    Returns
    -------
    list[sqlite3.Row]
        Dict‑like rows with keys: id, sender, subject, body, ai_draft, status.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, sender, subject, body, ai_draft, status "
            "FROM emails WHERE status = 'Pending' ORDER BY id ASC;"
        ).fetchall()
        return rows
    finally:
        conn.close()
