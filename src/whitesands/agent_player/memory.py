"""SQLite log of actions one game process has already called.

Each session reads only its own rows, so a new start() begins with an empty list.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from typing import Any

# Actions kept in full. Older ones are folded into one summary entry.
MAX_DONE = 50


def default_memory_path() -> str:
    return os.path.join(os.getcwd(), ".wsi", "agent-memory.sqlite")


def view_with_done(view: Any, done: list[dict[str, Any]]) -> Any:
    """Attach this session's action log to a see() payload."""
    if isinstance(view, dict):
        return {**view, "done": done}
    return {"view": view, "done": done}


class SessionMemory:
    def __init__(self, path: str) -> None:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, timeout=5, check_same_thread=False)
        self._db.execute("PRAGMA busy_timeout = 5000")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS actions (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              session_id TEXT NOT NULL,
              character TEXT NOT NULL,
              action TEXT NOT NULL,
              args TEXT NOT NULL,
              ok INTEGER NOT NULL,
              error TEXT
            );
            CREATE INDEX IF NOT EXISTS actions_by_session ON actions(session_id, id);
            CREATE TABLE IF NOT EXISTS summaries (
              session_id TEXT PRIMARY KEY,
              character TEXT NOT NULL,
              counts TEXT NOT NULL,
              last_error TEXT
            );
            """
        )
        self._db.commit()

    def record(self, session_id: str, character: str, entry: dict[str, Any]) -> None:
        args = entry.get("args") if isinstance(entry.get("args"), dict) else {}
        error = entry.get("error")
        with self._lock, self._db:
            self._db.execute(
                """
                INSERT INTO actions (session_id, character, action, args, ok, error)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    character,
                    entry["action"],
                    json.dumps(args, separators=(",", ":"), ensure_ascii=False),
                    1 if entry.get("ok") else 0,
                    error if error else None,
                ),
            )
            self._fold(session_id, character)

    def _fold(self, session_id: str, character: str) -> None:
        """Move rows past the newest 50 into the session's summary."""
        old = self._db.execute(
            "SELECT id, action, error FROM actions WHERE session_id = ? ORDER BY id DESC LIMIT -1 OFFSET ?",
            (session_id, MAX_DONE),
        ).fetchall()
        if not old:
            return
        before = self._summary(session_id) or {}
        counts: dict[str, int] = dict(before.get("summary") or {})
        for _, action, _ in old:
            counts[action] = counts.get(action, 0) + 1
        last_error = next((error for _, _, error in old if error), before.get("lastError"))
        self._db.execute(
            """
            INSERT INTO summaries (session_id, character, counts, last_error) VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET counts = excluded.counts, last_error = excluded.last_error
            """,
            (session_id, character, json.dumps(counts, separators=(",", ":"), ensure_ascii=False), last_error),
        )
        self._db.execute("DELETE FROM actions WHERE session_id = ? AND id <= ?", (session_id, old[0][0]))

    def _summary(self, session_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT counts, last_error FROM summaries WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        entry: dict[str, Any] = {"summary": json.loads(row[0])}
        if row[1]:
            entry["lastError"] = row[1]
        return entry

    def forget(self, session_id: str) -> None:
        """Delete everything kept for a session."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM actions WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM summaries WHERE session_id = ?", (session_id,))

    def done(self, session_id: str) -> list[dict[str, Any]]:
        """Oldest first: a summary of the older actions when there are any, then the newest 50."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT action, args, ok, error FROM (
                  SELECT id, action, args, ok, error FROM actions
                  WHERE session_id = ?
                  ORDER BY id DESC
                  LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, MAX_DONE),
            ).fetchall()
            summary = self._summary(session_id)
        result: list[dict[str, Any]] = [summary] if summary else []
        for action, args, ok, error in rows:
            entry: dict[str, Any] = {
                "action": action,
                "args": json.loads(args),
                "ok": ok == 1,
            }
            if error:
                entry["error"] = error
            result.append(entry)
        return result

    def close(self) -> None:
        with self._lock:
            self._db.close()
