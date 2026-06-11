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

# ===========================================================================
# Main panel — Review interface
# ===========================================================================
st.markdown("---")

# Clear, non‑technical instructions for the reviewer
st.markdown(
    "### 📝  Review the AI draft below\n"
    "Read the **original customer email** on the left.  "
    "The AI has prepared a **draft reply** on the right — "
    "make any edits you need, then click **Approve & Send Email**."
)

col_query, col_draft = st.columns(2)

with col_query:
    st.markdown("#### 📄  Original Customer Email")
    st.text_area(
        "Customer's message (read‑only)",
        value=selected_row["body"],
        height=340,
        disabled=True,
        # CRITICAL: key includes email_id so Streamlit creates a fresh widget
        # each time the user selects a different email in the sidebar.
        key=f"query_{email_id}",
    )

with col_draft:
    st.markdown("#### ✏️  AI Draft Reply  *(editable)*")
    edited_draft: str = st.text_area(
        "Edit the draft before sending",
        value=selected_row["ai_draft"],
        height=340,
        # CRITICAL: same per‑email key strategy for the editable area.
        key=f"draft_{email_id}",
    )
