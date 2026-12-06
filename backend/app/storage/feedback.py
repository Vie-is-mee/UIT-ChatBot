"""Data-minimized, transactional SQLite Feedback Store (fixes F12).

- NEVER touches legacy `backend/data/feedback/{likes,dislikes}.json`.
- NEVER stores raw user question or model answer.
- Optional bounded redacted note stored ONLY when explicit `consent_store_note=True`.
- One rating per (owner_hash, message_id) upsert.
- Aggregate-only stats (zero raw text leakage).
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from app.core.redaction import redact_text


class FeedbackStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    owner_hash TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    rating TEXT NOT NULL CHECK(rating IN ('like', 'dislike')),
                    consented_note TEXT,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (owner_hash, message_id)
                );
                """
            )
        finally:
            conn.close()

    def upsert_feedback(
        self,
        *,
        owner_hash: str,
        message_id: str,
        rating: str,
        consent_store_note: bool = False,
        note: Optional[str] = None,
    ) -> Dict[str, object]:
        if rating not in {"like", "dislike"}:
            raise ValueError("rating must be 'like' or 'dislike'")
        safe_note: Optional[str] = None
        if consent_store_note and note and note.strip():
            safe_note = redact_text(note.strip())[:300]

        now_utc = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    INSERT INTO feedback (owner_hash, message_id, rating, consented_note, created_at_utc, updated_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(owner_hash, message_id) DO UPDATE SET
                        rating = excluded.rating,
                        consented_note = excluded.consented_note,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (owner_hash, message_id, rating, safe_note, now_utc, now_utc),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            finally:
                conn.close()

        return {
            "status": "recorded",
            "message_id": message_id,
            "rating": rating,
            "note_stored": safe_note is not None,
        }

    def get_aggregate_stats(self) -> Dict[str, object]:
        """Aggregate counts ONLY — zero raw user questions, answers, or notes."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT rating, COUNT(*) AS cnt FROM feedback GROUP BY rating"
                ).fetchall()
                counts = {r["rating"]: int(r["cnt"]) for r in rows}
                likes = counts.get("like", 0)
                dislikes = counts.get("dislike", 0)
                total = likes + dislikes
                return {
                    "likes": likes,
                    "dislikes": dislikes,
                    "total": total,
                    "satisfaction_rate": round((likes / total) * 100.0, 1) if total > 0 else None,
                }
            finally:
                conn.close()
