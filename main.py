"""
main.py — Entry point for the HelloHospital HITL Email Agent.

Orchestrates the ingestion → draft‐generation → storage pipeline on a
60‑second polling loop.  Designed to run as a long‐lived background
process (e.g. via ``python main.py`` inside a tmux/screen session or as
a systemd service).
"""

from __future__ import annotations

import os
import time

# 1. Import load_dotenv from the dotenv package
from dotenv import load_dotenv

# 2. Call load_dotenv() immediately so it reads your .env file
# before importing the rest of your modules
load_dotenv()

from db import get_connection, init_db
from ingestion import fetch_unread_emails
from llm import generate_llm_draft

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
POLL_INTERVAL_SECONDS: int = 60


# ---------------------------------------------------------------------------
# Data‐access helpers
# ---------------------------------------------------------------------------
def insert_email(sender: str, subject: str, body: str, ai_draft: str) -> int:
    """Persist an email and its AI draft to the database.

    Parameters
    ----------
    sender   : str — email address of the sender
    subject  : str — email subject line
    body     : str — plain‐text body
    ai_draft : str — LLM‐generated draft reply

    Returns
    -------
    int
        The ``rowid`` (auto‑incremented ``id``) of the newly inserted row.
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO emails (sender, subject, body, ai_draft, status)
            VALUES (?, ?, ?, ?, 'Pending');
            """,
            (sender, subject, body, ai_draft),
        )
        conn.commit()
        row_id: int = cursor.lastrowid  # type: ignore[assignment]
        print(f"[DB] ✅ Inserted email #{row_id} from {sender}")
        return row_id
    finally:
        conn.close()


def process_emails() -> int:
    """Run one ingestion cycle: fetch → draft → store.

    Returns
    -------
    int
        Number of emails successfully processed in this cycle.
    """
    emails = fetch_unread_emails()
    if not emails:
        return 0

    processed = 0
    for record in emails:
        try:
            draft = generate_llm_draft(record["body"])
            insert_email(
                sender=record["sender"],
                subject=record["subject"],
                body=record["body"],
                ai_draft=draft
            )
            processed += 1
        except Exception as exc:
            print(f"[ERROR] Failed to process email from {record['sender']}: {exc}")

    return processed


# ---------------------------------------------------------------------------
# Main polling loop
# ---------------------------------------------------------------------------
def main() -> None:
    """Initialise the database and poll for new emails indefinitely."""
    print("=" * 60)
    print("  HelloHospital — HITL Email Agent  (Day 1: Ingestion)")
    print("=" * 60)

    init_db()

    print(f"\n[AGENT] 🚀 Starting polling loop (every {POLL_INTERVAL_SECONDS}s) …\n")

    while True:
        try:
            count = process_emails()
            if count:
                print(f"[AGENT] Processed {count} new email(s) this cycle.")
            else:
                print("[AGENT] No new emails. Sleeping …")
        except RuntimeError as exc:
            # Likely missing env vars — fatal, but keep the loop alive
            # so the operator can fix the config without restarting.
            print(f"[AGENT] ⚠️  Configuration error: {exc}")
        except Exception as exc:
            # Catch‐all so the daemon never silently dies.
            print(f"[AGENT] ❌ Unexpected error: {exc}")

        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()