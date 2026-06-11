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


# ---------------------------------------------------------------------------
# Streamlit UI — Page setup
# ---------------------------------------------------------------------------
import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="HelloHospital Support Queue",
    page_icon="🏥",
    layout="wide",
)

# ---- Header ----------------------------------------------------------------
st.title("🏥 HelloHospital Support Queue")
st.caption("Review AI‑drafted replies, make edits if needed, and send with one click.")

# ---- Load the pending queue -------------------------------------------------
pending: List[sqlite3.Row] = fetch_pending_emails()

if not pending:
    # Big, unmissable empty‑state so staff know there's nothing to do.
    st.markdown("<br>", unsafe_allow_html=True)
    st.success("## 🎉  Inbox Zero!\nYou are all caught up. Check back later for new emails.")
    st.balloons()
    st.stop()

# ---- Sidebar: email selector ------------------------------------------------
st.sidebar.header("📬  Pending Emails")

# Build human‑friendly labels: "From: alice@ex.com — Subject: Billing issue"
email_labels: List[str] = [
    f"From: {row['sender']}  —  Subject: {row['subject']}"
    for row in pending
]

selected_label: str = st.sidebar.selectbox(
    "Select an email to review:",
    options=email_labels,
    help="Pick an email from the queue.  The oldest emails appear first.",
)

# Resolve the selected label back to its row
selected_index: int = email_labels.index(selected_label)
selected_row: sqlite3.Row = pending[selected_index]
email_id: int = selected_row["id"]

# Show a quick metric so staff know how many emails are left
st.sidebar.markdown("---")
st.sidebar.metric(label="Emails remaining", value=len(pending))
