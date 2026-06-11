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
import smtplib
import sqlite3
from email.mime.text import MIMEText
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


def mark_as_sent(email_id: int) -> None:
    """Mark a reviewed email as 'Sent' in the database.

    Parameters
    ----------
    email_id : int
        Primary‑key ``id`` of the row to update.
    """
    conn: sqlite3.Connection = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "UPDATE emails SET status = 'Sent' WHERE id = ?;",
            (email_id,),
        )
        conn.commit()
    finally:
        conn.close()


def send_email(to_address: str, subject: str, body: str) -> None:
    """Send a reply via Gmail SMTP (TLS on port 587).

    Credentials are read from the environment variables ``EMAIL_ACCOUNT``
    and ``EMAIL_PASSWORD`` which must be set in the ``.env`` file.

    Parameters
    ----------
    to_address : str — the recipient (original sender of the support email)
    subject    : str — original subject line ("Re: " is prepended automatically)
    body       : str — the approved/edited reply text

    Raises
    ------
    RuntimeError
        If the SMTP credentials are missing from the environment.
    smtplib.SMTPException
        On any mail‑transport error.
    """
    smtp_user: str | None = os.getenv("EMAIL_ACCOUNT")
    smtp_pass: str | None = os.getenv("EMAIL_PASSWORD")

    if not smtp_user or not smtp_pass:
        raise RuntimeError(
            "Missing SMTP credentials — please set EMAIL_ACCOUNT and "
            "EMAIL_PASSWORD in the .env file."
        )

    msg = MIMEText(body)
    msg["From"]    = smtp_user
    msg["To"]      = to_address
    msg["Subject"] = f"Re: {subject}"

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, to_address, msg.as_string())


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

# ===========================================================================
# Action bar
# ===========================================================================
st.markdown("---")

# Prominent, full‑width primary button — impossible to miss.
if st.button(
    "✅  Approve & Send Email",
    type="primary",
    use_container_width=True,
):
    try:
        send_email(
            to_address=selected_row["sender"],
            subject=selected_row["subject"],
            body=edited_draft,
        )
        mark_as_sent(email_id)

        # Brief, friendly confirmation toast before the page refreshes.
        st.toast(
            f"✉️  Reply sent to {selected_row['sender']}!",
            icon="✅",
        )
        st.success(
            f"✉️  Reply sent to **{selected_row['sender']}** — "
            f"email #{email_id} marked as **Sent**."
        )

        # Refresh the queue so the sent email disappears immediately.
        st.rerun()

    except RuntimeError as exc:
        st.error(f"⚙️  **Configuration error:** {exc}")
    except smtplib.SMTPException as exc:
        st.error(f"📧  **Mail server error:** {exc}")
    except Exception as exc:
        st.error(f"❌  **Unexpected error:** {exc}")
