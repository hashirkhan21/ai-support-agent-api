"""SQLite-backed order lookup and support tickets."""
from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class Store:
    def __init__(self, db_path: str = ":memory:", orders_csv: str | Path | None = None):
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY, email TEXT, status TEXT, items TEXT, total_usd REAL,
                ordered_on TEXT, shipped_on TEXT, carrier TEXT, tracking TEXT, eta TEXT);
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, session_id TEXT, kind TEXT,
                email TEXT, order_id TEXT, summary TEXT, transcript TEXT, status TEXT DEFAULT 'open');
            """
        )
        if orders_csv:
            with open(orders_csv, newline="", encoding="utf-8") as f:
                rows = [tuple(r.values()) for r in csv.DictReader(f)]
            self.db.executemany("INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            self.db.commit()

    def lookup_order(self, order_id: str, email: str) -> dict | None:
        """Return the order only if the email matches the one on the order (no order data leaks)."""
        row = self.db.execute(
            "SELECT * FROM orders WHERE upper(order_id)=upper(?) AND lower(email)=lower(?)",
            (order_id.strip(), email.strip()),
        ).fetchone()
        return dict(row) if row else None

    def create_ticket(self, session_id: str, kind: str, summary: str, transcript: str,
                      email: str = "", order_id: str = "") -> int:
        cur = self.db.execute(
            "INSERT INTO tickets (created_at, session_id, kind, email, order_id, summary, transcript)"
            " VALUES (?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), session_id, kind, email, order_id, summary, transcript),
        )
        self.db.commit()
        return cur.lastrowid

    def tickets(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM tickets ORDER BY id DESC")]
