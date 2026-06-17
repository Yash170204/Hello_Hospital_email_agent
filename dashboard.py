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
import email.utils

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


def mark_as_sent(email_id: int, sender_alias: str, personality: str, final_reply: str) -> None:
    """Mark a reviewed email as 'Sent' in the database and save metadata.

    Parameters
    ----------
    email_id     : int — Primary‑key ``id`` of the row to update.
    sender_alias : str — The chosen email address alias used for sending.
    personality  : str — The personality style rules applied.
    final_reply  : str — The final text sent.
    """
    conn: sqlite3.Connection = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            UPDATE emails 
            SET status = 'Sent', 
                sender_alias = ?, 
                personality = ?, 
                final_reply = ? 
            WHERE id = ?;
            """,
            (sender_alias, personality, final_reply, email_id),
        )
        conn.commit()
    finally:
        conn.close()


def send_email(to_address: str, subject: str, body: str, sender_alias: str) -> None:
    """Send a reply via Gmail SMTP (TLS on port 587) with a custom From alias.

    Credentials are read from the environment variables ``EMAIL_ACCOUNT``
    and ``EMAIL_PASSWORD`` which must be set in the ``.env`` file.

    Parameters
    ----------
    to_address   : str — the recipient (original sender of the support email)
    subject      : str — original subject line ("Re: " is prepended automatically)
    body         : str — the approved/edited reply text
    sender_alias : str — the From header alias to present to the user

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
    msg["From"]    = sender_alias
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
st.title("🏥 HelloHospital AI Support Hub")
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

def get_clean_sender_label(row: sqlite3.Row) -> str:
    """Format the option to show a clean sender display name or ticket label."""
    sender = row['sender']
    email_id = row['id']
    name, addr = email.utils.parseaddr(sender)
    if name:
        return f"Ticket: {name} (#{email_id})"
    # If no name part, use the email prefix capitalized
    prefix = addr.split('@')[0] if '@' in addr else addr
    clean_prefix = prefix.replace('.', ' ').replace('-', ' ').title()
    return f"Ticket: {clean_prefix} (#{email_id})"

# Build unique, simplified labels
email_labels: List[str] = [
    get_clean_sender_label(row)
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

# Extract and parse sender info for header
sender_name, sender_email = email.utils.parseaddr(selected_row["sender"])
if not sender_name:
    sender_name = sender_email.split('@')[0].replace('.', ' ').replace('-', ' ').title()

# Metadata Header Panel
st.markdown(
    f"""
    <div style="background-color: #f8f9fa; padding: 16px; border-radius: 8px; margin-bottom: 20px; border-left: 5px solid #007bff; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <div>
                <span style="font-size: 1.25rem; font-weight: bold; color: #1e293b;">{sender_name}</span>
                <span style="font-size: 0.95rem; color: #64748b; margin-left: 10px;">&lt;{sender_email}&gt;</span>
            </div>
            <span style="background-color: #e2e8f0; color: #475569; padding: 4px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 500;">
                Ticket #{email_id}
            </span>
        </div>
        <div style="font-size: 1rem; color: #334155; margin-top: 6px;">
            <strong>Subject:</strong> {selected_row['subject']}
        </div>
    </div>
    """,
    unsafe_allow_html=True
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
        label_visibility="collapsed"
    )

with col_draft:
    st.markdown("#### ✏️  AI Draft Reply  *(editable)*")
    
    # ⚙️ Identity & Style Configuration Area
    st.markdown("##### ⚙️ Sender & Tone Configuration")
    col_sender, col_personality = st.columns(2)
    with col_sender:
        sender_alias = st.selectbox(
            "Send email from:",
            options=["hhm@hellohospital.in", "support@hellohospital.in"],
            help="Select the outgoing sender alias.",
            key=f"sender_alias_{email_id}"
        )
    with col_personality:
        personality = st.selectbox(
            "Response tone/style:",
            options=["Formal & Professional", "Empathetic & Warm", "Short & Direct"],
            help="Select the tone style for generation.",
            key=f"personality_{email_id}"
        )

    # Session state to track previous personality
    prev_personality_key = f"prev_personality_{email_id}"
    if prev_personality_key not in st.session_state:
        st.session_state[prev_personality_key] = "Formal & Professional"

    # Auto-regenerate on personality change
    if st.session_state[prev_personality_key] != personality:
        # Delete old state values to force Streamlit text area to refresh
        draft_key = f"edited_draft_{email_id}"
        widget_key = f"draft_widget_{email_id}"
        if draft_key in st.session_state:
            del st.session_state[draft_key]
        if widget_key in st.session_state:
            del st.session_state[widget_key]

        with st.spinner("Regenerating draft reply..."):
            from llm import generate_llm_draft
            new_draft = generate_llm_draft(selected_row["body"], personality=personality)
            st.session_state[draft_key] = new_draft
            st.session_state[prev_personality_key] = personality
            st.toast("Draft regenerated with new tone!", icon="🔄")

    # Initialize Session State for Draft (if it was deleted above, or on initial load)
    draft_key = f"edited_draft_{email_id}"
    if draft_key not in st.session_state:
        st.session_state[draft_key] = selected_row["ai_draft"]

    # Render the Text Area
    edited_draft: str = st.text_area(
        "Edit the draft before sending",
        value=st.session_state[draft_key],
        height=340,
        # CRITICAL: same per‑email key strategy for the editable area.
        key=f"draft_widget_{email_id}",
        label_visibility="collapsed"
    )
    
    # Update Session State with current text area value to preserve edits
    st.session_state[draft_key] = edited_draft
    
    # Render the button inside a neat column layout directly below the text area
    spacer, btn_col = st.columns([7, 3])
    with btn_col:
        btn_clicked = st.button(
            "✅  Approve & Send Email",
            type="primary",
            use_container_width=True,
            key=f"btn_{email_id}"
        )

# Trigger email dispatch and state updates on button click
if btn_clicked:
    try:
        # 1. Send SMTP mail
        send_email(
            to_address=selected_row["sender"],
            subject=selected_row["subject"],
            body=edited_draft,
            sender_alias=sender_alias
        )
        
        # 2. Mark as sent and update database
        mark_as_sent(
            email_id=email_id,
            sender_alias=sender_alias,
            personality=personality,
            final_reply=edited_draft
        )

        # 3. Add successful reply to semantic FAQ cache
        from llm import add_to_faq_cache
        add_to_faq_cache(selected_row["body"], edited_draft, personality=personality)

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
