"""Stateful match store (sqlite). Key: (shop, comp_id).

Enables incremental crawls: only new / name-changed products are re-matched;
confirmed human decisions are sticky; disappeared products are flagged not
deleted.
"""
from __future__ import annotations
import sqlite3
import time

from .schema import MatchResult

_DDL = """
CREATE TABLE IF NOT EXISTS matches (
    shop        TEXT NOT NULL,
    comp_id     TEXT NOT NULL,
    product_id  TEXT,
    confidence  REAL,
    method      TEXT,
    status      TEXT,            -- auto | review | no_match | confirmed | disappeared
    reason      TEXT,
    score       REAL,
    name_hash   TEXT,
    comp_name   TEXT,
    comp_price  REAL,
    comp_code   TEXT,            -- human-readable code shown in Excel (e.g. HAN, SKU)
    first_run   INTEGER,         -- run number in which this product first appeared
    decided_by  TEXT,            -- 'pipeline' | 'human'
    decided_at  REAL,
    last_seen   REAL,
    PRIMARY KEY (shop, comp_id)
);
CREATE TABLE IF NOT EXISTS runs (
    shop  TEXT PRIMARY KEY,
    seq   INTEGER NOT NULL
);
"""


class MatchStore:
    def __init__(self, path: str = "matches.db"):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_DDL)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Add columns to older databases created before these fields existed."""
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(matches)")}
        if "comp_code" not in cols:
            self.conn.execute("ALTER TABLE matches ADD COLUMN comp_code TEXT")
        if "first_run" not in cols:
            self.conn.execute("ALTER TABLE matches ADD COLUMN first_run INTEGER")

    # ---- run counter (one monotonically increasing seq per shop) ---- #
    def next_run(self, shop: str) -> int:
        """Start a new run for this shop and return its sequence number."""
        self.conn.execute("INSERT OR IGNORE INTO runs (shop, seq) VALUES (?, 0)", (shop,))
        self.conn.execute("UPDATE runs SET seq = seq + 1 WHERE shop = ?", (shop,))
        self.conn.commit()
        return self.current_run(shop)

    def current_run(self, shop: str) -> int:
        row = self.conn.execute("SELECT seq FROM runs WHERE shop = ?", (shop,)).fetchone()
        return row["seq"] if row else 0

    def set_first_run(self, shop: str, comp_ids: list[str], seq: int) -> None:
        """Stamp the run number on genuinely new products (only if not already set)."""
        self.conn.executemany(
            "UPDATE matches SET first_run = ? WHERE shop = ? AND comp_id = ? AND first_run IS NULL",
            [(seq, shop, cid) for cid in comp_ids])
        self.conn.commit()

    def get(self, shop: str, comp_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM matches WHERE shop=? AND comp_id=?", (shop, comp_id)).fetchone()

    def upsert(self, r: MatchResult, decided_by: str = "pipeline") -> None:
        now = time.time()
        self.conn.execute("""
            INSERT INTO matches (shop, comp_id, product_id, confidence, method, status,
                                 reason, score, name_hash, comp_name, comp_price, comp_code,
                                 decided_by, decided_at, last_seen)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(shop, comp_id) DO UPDATE SET
                product_id=excluded.product_id, confidence=excluded.confidence,
                method=excluded.method, status=excluded.status, reason=excluded.reason,
                score=excluded.score, name_hash=excluded.name_hash,
                comp_name=excluded.comp_name, comp_price=excluded.comp_price,
                comp_code=excluded.comp_code,
                decided_by=excluded.decided_by, decided_at=excluded.decided_at,
                last_seen=excluded.last_seen
        """, (r.shop, r.comp_id, r.product_id, r.confidence, r.method, r.status, r.reason,
              r.score, r.name_hash, r.comp_name, r.comp_price, r.comp_code,
              decided_by, now, now))
        self.conn.commit()

    def touch(self, shop: str, comp_id: str, price=None) -> None:
        """Refresh last_seen (and price) for an unchanged, kept match."""
        self.conn.execute(
            "UPDATE matches SET last_seen=?, comp_price=COALESCE(?, comp_price) "
            "WHERE shop=? AND comp_id=?", (time.time(), price, shop, comp_id))
        self.conn.commit()

    def confirm(self, shop: str, comp_id: str, product_id: str) -> None:
        """Human override -> sticky; never re-decided by the pipeline."""
        self.conn.execute(
            "UPDATE matches SET product_id=?, status='confirmed', decided_by='human', "
            "decided_at=? WHERE shop=? AND comp_id=?",
            (product_id, time.time(), shop, comp_id))
        self.conn.commit()

    def mark_missing(self, shop: str, seen_ids: set[str]) -> int:
        """Flag products in the store that were absent from the latest crawl."""
        rows = self.conn.execute(
            "SELECT comp_id FROM matches WHERE shop=? AND status!='disappeared'", (shop,)
        ).fetchall()
        gone = [r["comp_id"] for r in rows if r["comp_id"] not in seen_ids]
        for cid in gone:
            self.conn.execute(
                "UPDATE matches SET status='disappeared' WHERE shop=? AND comp_id=?", (shop, cid))
        self.conn.commit()
        return len(gone)

    def by_status(self, shop: str, statuses: tuple[str, ...]) -> set[str]:
        q = "SELECT comp_id FROM matches WHERE shop=? AND status IN (%s)" % \
            ",".join("?" * len(statuses))
        rows = self.conn.execute(q, (shop, *statuses)).fetchall()
        return {r["comp_id"] for r in rows}

    def all_for_shop(self, shop: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM matches WHERE shop=? ORDER BY status, comp_id", (shop,)).fetchall()
