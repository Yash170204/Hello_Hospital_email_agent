"""
dashboard.py — Streamlit review & approval UI for HelloHospital HITL Agent.

Phase 2: Allows a human reviewer to inspect incoming support emails,
edit AI‑generated draft replies, and approve/send them via SMTP.
"""

from __future__ import annotations

import os
import smtplib
import sqlite3
from email.mime.text import MIMEText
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


def mark_as_sent(email_id: int) -> None:
    """Update the status of a processed email to 'Sent'."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "UPDATE emails SET status = 'Sent' WHERE id = ?;", (email_id,)
        )
        conn.commit()
    finally:
        conn.close()


def send_email(to_address: str, subject: str, body: str) -> None:
    """Send an email via SMTP (Gmail TLS on port 587).

    Reads EMAIL_ACCOUNT and EMAIL_PASSWORD from environment variables
    loaded by ``load_dotenv()`` at module level.

    Parameters
    ----------
    to_address : str — recipient email address
    subject    : str — email subject line
    body       : str — plain‑text email body

    Raises
    ------
    RuntimeError
        If SMTP credentials are not configured.
    smtplib.SMTPException
        On any SMTP transport error.
    """
    smtp_user = os.getenv("EMAIL_ACCOUNT")
    smtp_pass = os.getenv("EMAIL_PASSWORD")

    if not smtp_user or not smtp_pass:
        raise RuntimeError(
            "Missing SMTP credentials: set EMAIL_ACCOUNT and EMAIL_PASSWORD in .env"
        )

    msg = MIMEText(body)
    msg["From"] = smtp_user
    msg["To"] = to_address
    msg["Subject"] = f"Re: {subject}"

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, to_address, msg.as_string())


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

# ---- Main panel: review interface -------------------------------------------
st.markdown("---")
st.subheader(f"📧  Reviewing: {selected_row['subject']}")
st.markdown(f"**From:** `{selected_row['sender']}`")

col_original, col_draft = st.columns(2)

with col_original:
    st.markdown("#### 📄 Original Email")
    st.text_area(
        "Email body (read‑only)",
        value=selected_row["body"],
        height=320,
        disabled=True,
        key=f"original_body_{selected_row['id']}",
    )

with col_draft:
    st.markdown("#### ✏️ AI Draft Reply")
    edited_draft = st.text_area(
        "Edit the draft before sending",
        value=selected_row["ai_draft"],
        height=320,
        key=f"editable_draft_{selected_row['id']}",
    )

# ---- Action buttons ---------------------------------------------------------
st.markdown("---")

btn_col, spacer = st.columns([1, 3])

with btn_col:
    if st.button("✅ Approve & Send", type="primary", use_container_width=True):
        try:
            send_email(
                to_address=selected_row["sender"],
                subject=selected_row["subject"],
                body=edited_draft,
            )
            mark_as_sent(selected_row["id"])
            st.success(
                f"✉️ Reply sent to **{selected_row['sender']}** and marked as Sent."
            )
            st.rerun()
        except RuntimeError as exc:
            st.error(f"⚙️ Configuration error: {exc}")
        except Exception as exc:
            st.error(f"❌ Failed to send email: {exc}")
