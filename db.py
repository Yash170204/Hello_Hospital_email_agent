"""
db.py — Database layer for HelloHospital HITL Agent.

Manages the SQLite database lifecycle: connection, schema creation,
and data‐access helpers for the `emails` table.
"""

import sqlite3
import sys
from pathlib import Path

# Force UTF-8 stdout/stderr to prevent UnicodeEncodeError on Windows terminals
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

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
    """Create the `emails` table if it does not already exist, and run migrations."""
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS emails (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                sender       TEXT,
                subject      TEXT,
                body         TEXT,
                ai_draft     TEXT,
                status       TEXT DEFAULT 'Pending',
                sender_alias TEXT,
                personality  TEXT,
                final_reply  TEXT
            );
            """
        )
        conn.commit()

        # Schema migration check: Add new columns if the table already existed without them
        cursor = conn.execute("PRAGMA table_info(emails);")
        columns = [row["name"] for row in cursor.fetchall()]

        new_cols = {
            "sender_alias": "TEXT",
            "personality": "TEXT",
            "final_reply": "TEXT"
        }
        for col, col_type in new_cols.items():
            if col not in columns:
                conn.execute(f"ALTER TABLE emails ADD COLUMN {col} {col_type};")
                print(f"[DB] ➕ Added column '{col}' to table 'emails'.")
        
        conn.commit()
        print("[DB] ✅ Database initialised — table 'emails' is ready.")
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
