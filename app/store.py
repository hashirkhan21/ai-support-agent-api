"""SQLite-backed order lookup and support tickets."""
from __future__ import annotations

import csv
import io
import re
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

ORDER_COLUMNS = ("order_id", "email", "status", "items", "total_usd", "ordered_on", "shipped_on", "carrier", "tracking", "eta")
REQUIRED_COLUMNS = ("order_id", "email", "status")


class Store:
    def __init__(self, db_path: str = ":memory:", orders_csv: str | Path | None = None):
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        # FastAPI runs sync endpoints on a thread pool, so requests share this one connection at the
        # same time; sqlite3 connections are not safe for that, hence one lock around every use.
        self.lock = threading.RLock()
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
            self.load_orders(orders_csv)

    def load_orders(self, orders_csv: str | Path) -> int:
        """Import an order export by column name, so column order and extra columns do not matter.

        The export is taken as the full list of orders: with a database file (DB_PATH), orders that
        are no longer in the export are removed on the next start instead of staying lookup-able.
        Tickets are kept. If the file has a problem, the orders already loaded are left as they were.
        """
        try:
            text = Path(orders_csv).read_text(encoding="utf-8-sig")  # -sig: Excel adds a BOM
        except UnicodeDecodeError:
            # re-saved from Excel on Windows: "Zoë" or "€" are cp1252 bytes, not UTF-8
            text = Path(orders_csv).read_text(encoding="cp1252")
        with io.StringIO(text, newline="") as f:
            reader = csv.DictReader(f)
            header = {(h or "").strip().lower(): h for h in reader.fieldnames or []}
            missing = [c for c in REQUIRED_COLUMNS if c not in header]
            if missing:
                raise ValueError(f"{orders_csv}: missing column(s) {', '.join(missing)}")
            rows = []
            for line_no, r in enumerate(reader, start=2):
                row = {c: (r.get(header[c]) or "").strip() if c in header else "" for c in ORDER_COLUMNS}
                if not any(row.values()):
                    continue  # a row of empty cells, as spreadsheets often leave at the end
                if not row["order_id"] or not row["email"]:
                    raise ValueError(f"{orders_csv}: line {line_no} needs an order_id and an email")
                try:
                    # "$1,234.50" and "1234.50 USD" are read as 1234.5
                    amount = re.sub(r"(?i)usd|\$|,|\s", "", row["total_usd"])
                    row["total_usd"] = float(amount) if amount else None
                except ValueError:
                    raise ValueError(
                        f"{orders_csv}: line {line_no} total_usd is not a number: {row['total_usd']!r}"
                    ) from None
                rows.append(tuple(row[c] for c in ORDER_COLUMNS))
        with self.lock:
            self.db.execute("DELETE FROM orders")
            self.db.executemany(f"INSERT OR REPLACE INTO orders ({', '.join(ORDER_COLUMNS)}) VALUES "
                                f"({', '.join('?' * len(ORDER_COLUMNS))})", rows)
            self.db.commit()
        return len(rows)

    def lookup_order(self, order_id: str, email: str) -> dict | None:
        """Return the order only if the email matches the one on the order (no order data leaks).

        A leading "#" is ignored on both sides: Shopify exports "#1001", and customers type "1001" or "#1001".
        """
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM orders WHERE upper(ltrim(order_id, '#'))=upper(ltrim(?, '#')) AND lower(email)=lower(?)",
                (order_id.strip(), email.strip()),
            ).fetchone()
        return dict(row) if row else None

    def create_ticket(self, session_id: str, kind: str, summary: str, transcript: str,
                      email: str = "", order_id: str = "") -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO tickets (created_at, session_id, kind, email, order_id, summary, transcript)"
                " VALUES (?,?,?,?,?,?,?)",
                (datetime.now(UTC).isoformat(timespec="seconds"), session_id, kind, email, order_id, summary, transcript),
            )
            self.db.commit()
            return cur.lastrowid

    def update_open_ticket(self, ticket_id: int, transcript: str, email: str = "", order_id: str = "") -> bool:
        """Refresh an open ticket's transcript (and fill in email/order if now known). False if closed or gone."""
        with self.lock:
            cur = self.db.execute(
                "UPDATE tickets SET transcript=?, email=COALESCE(NULLIF(?, ''), email),"
                " order_id=COALESCE(NULLIF(?, ''), order_id) WHERE id=? AND status='open'",
                (transcript, email, order_id, ticket_id),
            )
            self.db.commit()
            return cur.rowcount == 1

    def tickets(self, status: str | None = None, limit: int = 100) -> list[dict]:
        """Newest first, optionally only one status ("open" or "closed")."""
        sql, args = "SELECT * FROM tickets", []
        if status:
            sql += " WHERE status=?"
            args.append(status)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def close_ticket(self, ticket_id: int) -> dict | None:
        """Mark a ticket closed. Returns the ticket, or None if there is no such ticket."""
        with self.lock:
            self.db.execute("UPDATE tickets SET status='closed' WHERE id=?", (ticket_id,))
            self.db.commit()
            row = self.db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        return dict(row) if row else None
