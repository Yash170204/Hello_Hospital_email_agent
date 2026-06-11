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


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="HelloHospital Support Dashboard",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 HelloHospital Support Dashboard")
st.caption("Human‑in‑the‑Loop review queue — approve, edit, or escalate AI drafts.")

# Fetch the current queue
pending = fetch_pending_emails()

if not pending:
    st.success("🎉 **Inbox Zero!** No emails to review.")
    st.balloons()
    st.stop()

# ---- Sidebar: email selector ------------------------------------------------
st.sidebar.header("📬 Pending Emails")

email_options = {
    f"#{row['id']}  ·  {row['sender']}  —  {row['subject']}": idx
    for idx, row in enumerate(pending)
}

selected_label = st.sidebar.selectbox(
    "Choose an email to review:",
    options=list(email_options.keys()),
)

selected_row = pending[email_options[selected_label]]

st.sidebar.markdown("---")
st.sidebar.metric("Queue depth", len(pending))
