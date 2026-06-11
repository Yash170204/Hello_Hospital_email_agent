"""
db.py — Database layer for HelloHospital HITL Agent.

Manages the SQLite database lifecycle: connection, schema creation,
and data‐access helpers for the `emails` table.
"""

import sqlite3
from pathlib import Path

DB_PATH: str = str(Path(__file__).resolve().parent / "emails.db")


def get_connection() -> sqlite3.Connection:
    """Return a connection to the local SQLite database.

    The connection uses `Row` row‐factory so queries return dict‐like
    objects instead of plain tuples.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the `emails` table if it does not already exist.

    Schema
    ------
    id       : INTEGER PRIMARY KEY AUTOINCREMENT
    sender   : TEXT — email address of the sender
    subject  : TEXT — email subject line
    body     : TEXT — plain‐text body content
    ai_draft : TEXT — LLM‐generated draft reply (nullable)
    status   : TEXT — workflow status, defaults to 'Pending'
    """
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS emails (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                sender   TEXT,
                subject  TEXT,
                body     TEXT,
                ai_draft TEXT,
                status   TEXT DEFAULT 'Pending'
            );
            """
        )
        conn.commit()
        print("[DB] ✅ Database initialised — table 'emails' is ready.")
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
