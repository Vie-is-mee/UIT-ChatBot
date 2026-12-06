"""Owner-isolated, CAS-versioned, atomic single-flight Session Store (fixes F11).

Supports SQLite (WAL transactional) and bounded LRU+TTL in-memory store (with injectable clock).
Guarantees:
- Server-issued session_id and >=192-bit owner_token (SHA-256 hashed at rest, constant-time verified).
- Unauthorized or unknown session IDs both fail with NotFoundError(404) to prevent enumeration.
- Single in-flight turn per session via atomic lease + CAS revision check.
- Cancelled or deleted sessions NEVER accept late commits.
- Idempotent retry by client_request_id (same body replays final envelope; different body -> 409).
- Strictly bounded history (MAX_HISTORY_TURNS completed turns, not 2x) and bounded store size + TTL.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.core.auth import generate_opaque_id, generate_owner_token, hash_secret, verify_secret
from app.core.contracts import (
    AnswerEnvelope,
    AnswerStatus,
    SessionCreateResponse,
    SessionHistoryResponse,
    SessionTurnSummary,
    sha256_canonical,
)
from app.core.errors import AuthError, ConflictError, NotFoundError

_COMMITTABLE_STATUSES = frozenset({
    AnswerStatus.ANSWERED,
    AnswerStatus.PARTIAL,
    AnswerStatus.INSUFFICIENT_EVIDENCE,
    AnswerStatus.NEEDS_CLARIFICATION,
    AnswerStatus.CONFLICTING_EVIDENCE,
})


@dataclass
class TurnLease:
    session_id: str
    turn_id: str
    lease_token: str
    expected_revision: int
    turn_seq: int
    history_snapshot: List[Dict[str, Any]]
    idempotent_replay: Optional[AnswerEnvelope] = None


@dataclass
class _MemSession:
    session_id: str
    owner_hash: str
    revision: int
    next_turn_seq: int
    created_at_mono: float
    expires_at_mono: float
    expires_at_utc: str
    deleted: bool = False
    inflight_turn_id: Optional[str] = None
    inflight_lease_token: Optional[str] = None
    inflight_expires_at: float = 0.0
    turns: List[Dict[str, Any]] = field(default_factory=list)
    committed_message_ids: set[str] = field(default_factory=set)
    idempotency: Dict[str, Tuple[str, Dict[str, Any]]] = field(default_factory=dict)


class SessionStore:
    """Thread-safe, atomic session store backed by SQLite or bounded in-memory LRU."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        ttl_seconds: float = 60 * 60 * 24 * 7,
        max_sessions: int = 1000,
        max_history_turns: int = 3,
        lease_ttl_seconds: float = 35.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = max(1.0, float(ttl_seconds))
        self._max_sessions = max(1, int(max_sessions))
        self._max_history = max(1, int(max_history_turns))
        self._lease_ttl = max(1.0, float(lease_ttl_seconds))
        self._clock = clock
        self._lock = threading.RLock()
        self._mem: OrderedDict[str, _MemSession] = OrderedDict()
        self._turn_index: Dict[str, Tuple[str, str]] = {}  # turn_id -> (session_id, owner_hash)
        self._cancelled_turns: set[str] = set()
        self._committed_turns: set[str] = set()
        self._db_path = db_path

        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_sqlite()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        conn = sqlite3.connect(str(self._db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_sqlite(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_hash TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 0,
                    next_turn_seq INTEGER NOT NULL DEFAULT 1,
                    created_at_epoch REAL NOT NULL,
                    last_access_epoch REAL NOT NULL,
                    expires_at_epoch REAL NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    inflight_turn_id TEXT,
                    inflight_lease_token TEXT,
                    inflight_expires_at REAL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    turn_seq INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    scope_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    evidence_ids_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS turn_registry (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    owner_hash TEXT NOT NULL,
                    state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency (
                    session_id TEXT NOT NULL,
                    client_request_id TEXT NOT NULL,
                    body_hash TEXT NOT NULL,
                    envelope_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, client_request_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                """
            )
        finally:
            conn.close()

    def _now_epoch(self) -> float:
        return time.time() if self._db_path is not None else self._clock()

    def _evict_mem(self, now: float) -> None:
        expired = [sid for sid, rec in self._mem.items() if rec.deleted or now >= rec.expires_at_mono]
        for sid in expired:
            self._mem.pop(sid, None)
        while len(self._mem) >= self._max_sessions:
            self._mem.popitem(last=False)

    def create_session(self) -> SessionCreateResponse:
        session_id = generate_opaque_id("sess")
        owner_token = generate_owner_token()
        owner_hash = hash_secret(owner_token)
        expires_dt = datetime.now(timezone.utc) + timedelta(seconds=self._ttl)
        expires_utc = expires_dt.isoformat()

        with self._lock:
            if self._db_path is None:
                now = self._clock()
                self._evict_mem(now)
                self._mem[session_id] = _MemSession(
                    session_id=session_id,
                    owner_hash=owner_hash,
                    revision=0,
                    next_turn_seq=1,
                    created_at_mono=now,
                    expires_at_mono=now + self._ttl,
                    expires_at_utc=expires_utc,
                )
            else:
                now = self._now_epoch()
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE;")
                    conn.execute("DELETE FROM sessions WHERE deleted = 1 OR expires_at_epoch < ?", (now,))
                    conn.execute(
                        """
                        INSERT INTO sessions (
                            session_id, owner_hash, revision, next_turn_seq,
                            created_at_epoch, last_access_epoch, expires_at_epoch, expires_at_utc
                        ) VALUES (?, ?, 0, 1, ?, ?, ?, ?)
                        """,
                        (session_id, owner_hash, now, now, now + self._ttl, expires_utc),
                    )
                    conn.execute("COMMIT;")
                except Exception:
                    conn.execute("ROLLBACK;")
                    raise
                finally:
                    conn.close()

        return SessionCreateResponse(
            session_id=session_id,
            owner_token=owner_token,
            revision=0,
            expires_at_utc=expires_utc,
        )

    def _require_owner_token(self, owner_token: Optional[str]) -> str:
        if not owner_token or not owner_token.strip():
            raise AuthError("Missing owner credential for session operation.")
        return owner_token.strip()

    def get_history(self, session_id: str, owner_token: Optional[str]) -> SessionHistoryResponse:
        tok = self._require_owner_token(owner_token)
        with self._lock:
            if self._db_path is None:
                now = self._clock()
                rec = self._mem.get(session_id)
                if rec is None or rec.deleted or now >= rec.expires_at_mono or not verify_secret(tok, rec.owner_hash):
                    raise NotFoundError("Session not found.")
                self._mem.move_to_end(session_id)
                turns = [SessionTurnSummary(**t) for t in rec.turns[-self._max_history :]]
                return SessionHistoryResponse(
                    session_id=session_id,
                    revision=rec.revision,
                    turn_count=len(turns),
                    expires_at_utc=rec.expires_at_utc,
                    turns=turns,
                )

            now = self._now_epoch()
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if (
                    row is None
                    or row["deleted"]
                    or now >= row["expires_at_epoch"]
                    or not verify_secret(tok, row["owner_hash"])
                ):
                    raise NotFoundError("Session not found.")
                t_rows = conn.execute(
                    "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_seq ASC",
                    (session_id,),
                ).fetchall()
                turns = [
                    SessionTurnSummary(
                        turn_id=r["turn_id"],
                        turn_seq=r["turn_seq"],
                        question=r["question"],
                        answer=r["answer"],
                        scope=json.loads(r["scope_json"]),
                        status=AnswerStatus(r["status"]),
                        evidence_ids=json.loads(r["evidence_ids_json"]),
                        created_at_utc=r["created_at_utc"],
                    )
                    for r in t_rows[-self._max_history :]
                ]
                return SessionHistoryResponse(
                    session_id=session_id,
                    revision=int(row["revision"]),
                    turn_count=len(turns),
                    expires_at_utc=str(row["expires_at_utc"]),
                    turns=turns,
                )
            finally:
                conn.close()

    def verify_message_ownership(self, session_id: str, message_id: str, owner_token: Optional[str]) -> str:
        """Verify owner owns session_id AND message_id was committed in this session. Returns owner_hash."""
        tok = self._require_owner_token(owner_token)
        with self._lock:
            if self._db_path is None:
                now = self._clock()
                rec = self._mem.get(session_id)
                if rec is None or rec.deleted or now >= rec.expires_at_mono or not verify_secret(tok, rec.owner_hash):
                    raise NotFoundError("Session not found.")
                if message_id not in rec.committed_message_ids:
                    raise NotFoundError("Message not found in session.")
                return rec.owner_hash

            now = self._now_epoch()
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if (
                    row is None
                    or row["deleted"]
                    or now >= row["expires_at_epoch"]
                    or not verify_secret(tok, row["owner_hash"])
                ):
                    raise NotFoundError("Session not found.")
                t = conn.execute(
                    "SELECT 1 FROM turns WHERE session_id = ? AND turn_id = ?",
                    (session_id, message_id),
                ).fetchone()
                if t is None:
                    raise NotFoundError("Message not found in session.")
                return str(row["owner_hash"])
            finally:
                conn.close()

    def acquire_turn_lease(
        self,
        *,
        session_id: str,
        owner_token: Optional[str],
        client_request_id: Optional[str],
        request_body_for_hash: Dict[str, Any],
        expected_revision: Optional[int] = None,
    ) -> TurnLease:
        tok = self._require_owner_token(owner_token)
        body_hash = sha256_canonical(request_body_for_hash)
        turn_id = generate_opaque_id("turn")
        lease_token = generate_opaque_id("lease")

        with self._lock:
            if self._db_path is None:
                now = self._clock()
                rec = self._mem.get(session_id)
                if rec is None or rec.deleted or now >= rec.expires_at_mono or not verify_secret(tok, rec.owner_hash):
                    raise NotFoundError("Session not found.")

                if client_request_id and client_request_id in rec.idempotency:
                    prev_hash, prev_env = rec.idempotency[client_request_id]
                    if prev_hash != body_hash:
                        raise ConflictError("client_request_id already used with different request payload.")
                    return TurnLease(
                        session_id=session_id,
                        turn_id=prev_env["turn_id"],
                        lease_token="",
                        expected_revision=rec.revision,
                        turn_seq=rec.next_turn_seq,
                        history_snapshot=[],
                        idempotent_replay=AnswerEnvelope(**prev_env),
                    )

                if expected_revision is not None and rec.revision != expected_revision:
                    raise ConflictError(f"Stale session revision: expected {expected_revision}, actual {rec.revision}.")

                if rec.inflight_turn_id is not None and now < rec.inflight_expires_at:
                    raise ConflictError("Another turn is currently in-flight for this session.")

                rec.inflight_turn_id = turn_id
                rec.inflight_lease_token = lease_token
                rec.inflight_expires_at = now + self._lease_ttl
                self._turn_index[turn_id] = (session_id, rec.owner_hash)
                history_copy = [dict(t) for t in rec.turns[-self._max_history :]]
                return TurnLease(
                    session_id=session_id,
                    turn_id=turn_id,
                    lease_token=lease_token,
                    expected_revision=rec.revision,
                    turn_seq=rec.next_turn_seq,
                    history_snapshot=history_copy,
                )

            now = self._now_epoch()
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if (
                    row is None
                    or row["deleted"]
                    or now >= row["expires_at_epoch"]
                    or not verify_secret(tok, row["owner_hash"])
                ):
                    conn.execute("ROLLBACK;")
                    raise NotFoundError("Session not found.")

                if client_request_id:
                    idem = conn.execute(
                        "SELECT body_hash, envelope_json FROM idempotency WHERE session_id = ? AND client_request_id = ?",
                        (session_id, client_request_id),
                    ).fetchone()
                    if idem is not None:
                        conn.execute("ROLLBACK;")
                        if idem["body_hash"] != body_hash:
                            raise ConflictError("client_request_id already used with different request payload.")
                        env = AnswerEnvelope(**json.loads(idem["envelope_json"]))
                        return TurnLease(
                            session_id=session_id,
                            turn_id=env.turn_id,
                            lease_token="",
                            expected_revision=int(row["revision"]),
                            turn_seq=int(row["next_turn_seq"]),
                            history_snapshot=[],
                            idempotent_replay=env,
                        )

                if expected_revision is not None and int(row["revision"]) != expected_revision:
                    conn.execute("ROLLBACK;")
                    raise ConflictError(
                        f"Stale session revision: expected {expected_revision}, actual {row['revision']}."
                    )

                if row["inflight_turn_id"] is not None and now < float(row["inflight_expires_at"] or 0.0):
                    conn.execute("ROLLBACK;")
                    raise ConflictError("Another turn is currently in-flight for this session.")

                conn.execute(
                    """
                    UPDATE sessions
                    SET inflight_turn_id = ?, inflight_lease_token = ?, inflight_expires_at = ?, last_access_epoch = ?
                    WHERE session_id = ?
                    """,
                    (turn_id, lease_token, now + self._lease_ttl, now, session_id),
                )
                conn.execute(
                    "INSERT INTO turn_registry (turn_id, session_id, owner_hash, state) VALUES (?, ?, ?, 'inflight')",
                    (turn_id, session_id, row["owner_hash"]),
                )
                t_rows = conn.execute(
                    "SELECT * FROM turns WHERE session_id = ? ORDER BY turn_seq ASC",
                    (session_id,),
                ).fetchall()
                conn.execute("COMMIT;")
                history_copy = [
                    {
                        "turn_id": r["turn_id"],
                        "turn_seq": r["turn_seq"],
                        "question": r["question"],
                        "answer": r["answer"],
                        "scope": json.loads(r["scope_json"]),
                        "status": r["status"],
                        "evidence_ids": json.loads(r["evidence_ids_json"]),
                        "created_at_utc": r["created_at_utc"],
                    }
                    for r in t_rows[-self._max_history :]
                ]
                return TurnLease(
                    session_id=session_id,
                    turn_id=turn_id,
                    lease_token=lease_token,
                    expected_revision=int(row["revision"]),
                    turn_seq=int(row["next_turn_seq"]),
                    history_snapshot=history_copy,
                )
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    def commit_turn(
        self,
        *,
        lease: TurnLease,
        question: str,
        envelope: AnswerEnvelope,
        client_request_id: Optional[str],
        request_body_for_hash: Dict[str, Any],
    ) -> Tuple[bool, Optional[int]]:
        """Atomically commit a completed turn under CAS. Returns (committed, new_revision)."""
        if envelope.status not in _COMMITTABLE_STATUSES:
            self.release_lease(lease)
            return False, None

        created_utc = datetime.now(timezone.utc).isoformat()
        body_hash = sha256_canonical(request_body_for_hash)
        ev_ids = [c.evidence_id for c in envelope.citations]

        with self._lock:
            if self._db_path is None:
                now = self._clock()
                rec = self._mem.get(lease.session_id)
                if (
                    rec is None
                    or rec.deleted
                    or now >= rec.expires_at_mono
                    or lease.turn_id in self._cancelled_turns
                    or rec.revision != lease.expected_revision
                    or rec.inflight_turn_id != lease.turn_id
                    or rec.inflight_lease_token != lease.lease_token
                ):
                    return False, None

                new_rev = rec.revision + 1
                final_env = envelope.model_copy(update={"session_revision": new_rev})
                rec.turns.append(
                    {
                        "turn_id": lease.turn_id,
                        "turn_seq": lease.turn_seq,
                        "question": question,
                        "answer": final_env.answer,
                        "scope": list(final_env.scope),
                        "status": final_env.status,
                        "evidence_ids": ev_ids,
                        "created_at_utc": created_utc,
                    }
                )
                if len(rec.turns) > self._max_history:
                    rec.turns = rec.turns[-self._max_history :]
                rec.committed_message_ids.add(lease.turn_id)
                rec.revision = new_rev
                rec.next_turn_seq += 1
                rec.inflight_turn_id = None
                rec.inflight_lease_token = None
                rec.inflight_expires_at = 0.0
                if client_request_id:
                    rec.idempotency[client_request_id] = (body_hash, final_env.model_dump(mode="json"))
                self._committed_turns.add(lease.turn_id)
                return True, new_rev

            now = self._now_epoch()
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (lease.session_id,)).fetchone()
                treg = conn.execute("SELECT state FROM turn_registry WHERE turn_id = ?", (lease.turn_id,)).fetchone()
                if (
                    row is None
                    or row["deleted"]
                    or now >= row["expires_at_epoch"]
                    or treg is None
                    or treg["state"] != "inflight"
                    or int(row["revision"]) != lease.expected_revision
                    or row["inflight_turn_id"] != lease.turn_id
                    or row["inflight_lease_token"] != lease.lease_token
                ):
                    conn.execute("ROLLBACK;")
                    return False, None

                new_rev = int(row["revision"]) + 1
                final_env = envelope.model_copy(update={"session_revision": new_rev})
                conn.execute(
                    """
                    INSERT INTO turns (
                        turn_id, session_id, turn_seq, question, answer,
                        scope_json, status, evidence_ids_json, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lease.turn_id,
                        lease.session_id,
                        lease.turn_seq,
                        question,
                        final_env.answer,
                        json.dumps(list(final_env.scope)),
                        final_env.status.value,
                        json.dumps(ev_ids),
                        created_utc,
                    ),
                )
                # Keep at most max_history turns per session
                conn.execute(
                    """
                    DELETE FROM turns
                    WHERE session_id = ? AND turn_seq NOT IN (
                        SELECT turn_seq FROM turns WHERE session_id = ? ORDER BY turn_seq DESC LIMIT ?
                    )
                    """,
                    (lease.session_id, lease.session_id, self._max_history),
                )
                conn.execute(
                    """
                    UPDATE sessions
                    SET revision = ?, next_turn_seq = next_turn_seq + 1,
                        inflight_turn_id = NULL, inflight_lease_token = NULL, inflight_expires_at = 0,
                        last_access_epoch = ?
                    WHERE session_id = ?
                    """,
                    (new_rev, now, lease.session_id),
                )
                conn.execute("UPDATE turn_registry SET state = 'committed' WHERE turn_id = ?", (lease.turn_id,))
                if client_request_id:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO idempotency (session_id, client_request_id, body_hash, envelope_json)
                        VALUES (?, ?, ?, ?)
                        """,
                        (lease.session_id, client_request_id, body_hash, json.dumps(final_env.model_dump(mode="json"), ensure_ascii=False)),
                    )
                conn.execute("COMMIT;")
                return True, new_rev
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    def release_lease(self, lease: TurnLease) -> None:
        with self._lock:
            if self._db_path is None:
                rec = self._mem.get(lease.session_id)
                if rec and rec.inflight_turn_id == lease.turn_id and rec.inflight_lease_token == lease.lease_token:
                    rec.inflight_turn_id = None
                    rec.inflight_lease_token = None
                    rec.inflight_expires_at = 0.0
                return
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    """
                    UPDATE sessions
                    SET inflight_turn_id = NULL, inflight_lease_token = NULL, inflight_expires_at = 0
                    WHERE session_id = ? AND inflight_turn_id = ? AND inflight_lease_token = ?
                    """,
                    (lease.session_id, lease.turn_id, lease.lease_token),
                )
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
            finally:
                conn.close()

    def cancel_turn(self, turn_id: str, owner_token: Optional[str]) -> str:
        """Idempotently cancel an owned turn and invalidate its CAS lease so no late commit can succeed."""
        tok = self._require_owner_token(owner_token)
        with self._lock:
            if self._db_path is None:
                meta = self._turn_index.get(turn_id)
                if meta is None:
                    raise NotFoundError("Turn not found.")
                sid, owner_hash = meta
                if not verify_secret(tok, owner_hash):
                    raise NotFoundError("Turn not found.")
                if turn_id in self._committed_turns:
                    return "already_final"
                self._cancelled_turns.add(turn_id)
                rec = self._mem.get(sid)
                if rec and rec.inflight_turn_id == turn_id:
                    rec.inflight_turn_id = None
                    rec.inflight_lease_token = None
                    rec.inflight_expires_at = 0.0
                    rec.revision += 1
                return "cancelled"

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                treg = conn.execute("SELECT * FROM turn_registry WHERE turn_id = ?", (turn_id,)).fetchone()
                if treg is None or not verify_secret(tok, treg["owner_hash"]):
                    conn.execute("ROLLBACK;")
                    raise NotFoundError("Turn not found.")
                if treg["state"] == "committed":
                    conn.execute("ROLLBACK;")
                    return "already_final"
                conn.execute("UPDATE turn_registry SET state = 'cancelled' WHERE turn_id = ?", (turn_id,))
                conn.execute(
                    """
                    UPDATE sessions
                    SET revision = revision + 1,
                        inflight_turn_id = NULL, inflight_lease_token = NULL, inflight_expires_at = 0
                    WHERE session_id = ? AND inflight_turn_id = ?
                    """,
                    (treg["session_id"], turn_id),
                )
                conn.execute("COMMIT;")
                return "cancelled"
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

    def delete_session(self, session_id: str, owner_token: Optional[str]) -> None:
        tok = self._require_owner_token(owner_token)
        with self._lock:
            if self._db_path is None:
                rec = self._mem.get(session_id)
                if rec is None or rec.deleted or not verify_secret(tok, rec.owner_hash):
                    raise NotFoundError("Session not found.")
                if rec.inflight_turn_id:
                    self._cancelled_turns.add(rec.inflight_turn_id)
                rec.deleted = True
                rec.turns.clear()
                rec.idempotency.clear()
                rec.inflight_turn_id = None
                rec.inflight_lease_token = None
                self._mem.pop(session_id, None)
                return

            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
                if row is None or row["deleted"] or not verify_secret(tok, row["owner_hash"]):
                    conn.execute("ROLLBACK;")
                    raise NotFoundError("Session not found.")
                if row["inflight_turn_id"]:
                    conn.execute(
                        "UPDATE turn_registry SET state = 'cancelled' WHERE turn_id = ?",
                        (row["inflight_turn_id"],),
                    )
                conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM idempotency WHERE session_id = ?", (session_id,))
                conn.execute(
                    "UPDATE sessions SET deleted = 1, revision = revision + 1, inflight_turn_id = NULL, inflight_lease_token = NULL WHERE session_id = ?",
                    (session_id,),
                )
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
