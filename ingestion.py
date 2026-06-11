"""
ingestion.py — IMAP email ingestion for HelloHospital HITL Agent.

Connects to an IMAP mailbox using credentials sourced from environment
variables and fetches all unread emails, returning them as a list of
structured dictionaries.
"""

from __future__ import annotations

import datetime
import email
import imaplib
import os
from email.header import decode_header
from typing import List, TypedDict


class EmailRecord(TypedDict):
    """Typed shape of a single ingested email."""

    sender: str
    subject: str
    body: str


def _decode_header_value(raw: str | None) -> str:
    """Safely decode an RFC‑2047 encoded email header into a plain string."""
    if raw is None:
        return ""
    parts = decode_header(raw)
    decoded_fragments: list[str] = []
    for fragment, charset in parts:
        if isinstance(fragment, bytes):
            decoded_fragments.append(fragment.decode(charset or "utf-8", errors="replace"))
        else:
            decoded_fragments.append(fragment)
    return "".join(decoded_fragments)


def _extract_text_body(msg: email.message.Message) -> str:
    """Walk a MIME message tree and return the first text/plain part."""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            content_disp = str(part.get("Content-Disposition", ""))
            if content_type == "text/plain" and "attachment" not in content_disp:
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace")
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            return payload.decode(charset, errors="replace")
    return ""


def fetch_unread_emails() -> List[EmailRecord]:
    """Fetch all unread (UNSEEN) emails from the configured IMAP mailbox.

    Environment Variables
    ---------------------
    IMAP_SERVER   : str — IMAP host, e.g. ``imap.gmail.com``
    EMAIL_ACCOUNT : str — login email address
    EMAIL_PASSWORD: str — app‐specific password or account password

    Returns
    -------
    list[EmailRecord]
        A list of dicts with keys ``sender``, ``subject``, and ``body``.

    Raises
    ------
    RuntimeError
        If any of the required environment variables are missing.
    """
    imap_server = os.getenv("IMAP_SERVER")
    email_account = os.getenv("EMAIL_ACCOUNT")
    email_password = os.getenv("EMAIL_PASSWORD")

    if not all([imap_server, email_account, email_password]):
        raise RuntimeError(
            "Missing one or more required env vars: "
            "IMAP_SERVER, EMAIL_ACCOUNT, EMAIL_PASSWORD"
        )

    emails: List[EmailRecord] = []

    # Connect and authenticate
    mail = imaplib.IMAP4_SSL(imap_server)  # type: ignore[arg-type]
    try:
        mail.login(email_account, email_password)  # type: ignore[arg-type]
        mail.select("inbox")

        # 1. Format today's date dynamically to match IMAP standards (e.g., "11-Jun-2026")
        today = datetime.date.today().strftime("%d-%b-%Y")

        # 2. Search for unread messages arriving only from today onwards
        search_criterion = f'(UNSEEN SINCE {today})'
        status, message_ids = mail.search(None, search_criterion)
        
        if status != "OK" or not message_ids[0]:
            print("[INGEST] No new unread emails found for today.")
            return emails

        for msg_id in message_ids[0].split():
            _, msg_data = mail.fetch(msg_id, "(RFC822)")
            if msg_data is None or msg_data[0] is None:
                continue

            raw_email = msg_data[0][1]  # type: ignore[index]
            msg = email.message_from_bytes(raw_email)  # type: ignore[arg-type]

            record: EmailRecord = {
                "sender": _decode_header_value(msg.get("From")),
                "subject": _decode_header_value(msg.get("Subject")),
                "body": _extract_text_body(msg),
            }
            emails.append(record)
            print(f"[INGEST] 📩 Fetched email from {record['sender']}: {record['subject']}")

    finally:
        try:
            mail.logout()
        except Exception:
            pass  # Graceful shutdown even if logout fails

    return emails