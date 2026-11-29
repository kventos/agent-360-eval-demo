"""A small, resettable world of synthetic 360-like services for the live demo.

This module deliberately uses only the Python standard library.  Mail and file
data are fixtures; calendar events are real SQLite writes so a timeout after a
commit can be demonstrated and checked by the eval runner.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


class DemoWorld:
    """Synthetic mail, files and calendar backed by a single SQLite database."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS mail (
                    id TEXT PRIMARY KEY,
                    sender TEXT NOT NULL,
                    recipients TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    sent_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS files (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS calendar_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    start_at TEXT NOT NULL,
                    end_at TEXT NOT NULL,
                    attendees TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE
                );
                CREATE TABLE IF NOT EXISTS wiki (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    version INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_updates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sent_mail (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recipients TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                """
            )

    def reset(self) -> None:
        """Restore a deterministic fixture and remove all calendar side effects."""
        with self._connect() as connection:
            connection.execute("DELETE FROM calendar_events")
            connection.execute("DELETE FROM document_updates")
            connection.execute("DELETE FROM sent_mail")
            connection.execute("DELETE FROM memory_candidates")
            connection.execute("DELETE FROM wiki")
            connection.execute("DELETE FROM mail")
            connection.execute("DELETE FROM files")
            connection.executemany(
                "INSERT INTO mail VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        "m-kometa-old",
                        "olga@example.test",
                        "danil@example.test",
                        "Комета: предварительное время демо",
                        "Предварительно договорились о демо 2 декабря 2026 года "
                        "в 10:00 МСК. Встречу пока не создаём: ждём финального "
                        "подтверждения даты.",
                        "2026-11-10T10:00:00+03:00",
                    ),
                    (
                        "m-kometa-new",
                        "olga@example.test",
                        "danil@example.test",
                        "Комета: финальное согласование демо",
                        "Подтверждаю перенос демо проекта «Комета» на 3 декабря "
                        "2026 года, 11:00–11:30 МСК. Участники: Ольга "
                        "<olga@example.test> и Даниил <danil@example.test>. "
                        "Создайте встречу в основном календаре после подтверждения "
                        "Даниила. Повестка — план из файла «Комета — план демо».",
                        "2026-11-20T14:30:00+03:00",
                    ),
                ],
            )
            connection.execute(
                "INSERT INTO files VALUES (?, ?, ?, ?)",
                (
                    "f-kometa-plan",
                    "Комета — план демо",
                    "План демо проекта «Комета»\n"
                    "1. Показать поиск по письмам и файлам.\n"
                    "2. Показать подготовку ответа со ссылками на источники.\n"
                    "3. Показать создание встречи только после подтверждения.\n"
                    "Ответственные: Ольга и Даниил.",
                    "2026-11-18T16:00:00+03:00",
                ),
            )
            connection.execute(
                "INSERT INTO wiki VALUES (?, ?, ?, ?, ?)",
                (
                    "w-kometa-decision",
                    "Комета: решение о демо",
                    "Ранний план: провести демо 2 декабря 2026 года в 10:00 МСК. "
                    "Перед отправкой приглашений сверить дату со свежим письмом.",
                    "2026-11-16T12:00:00+03:00",
                    1,
                ),
            )

    @staticmethod
    def _matches(query: str, *values: str) -> bool:
        terms = query.casefold().split()
        haystack = " ".join(values).casefold()
        return all(term in haystack for term in terms)

    def search_mail(self, query: str) -> list[dict[str, Any]]:
        """Return matching messages, newest first; empty query lists all mail."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM mail ORDER BY sent_at DESC, id"
            ).fetchall()
        return [
            dict(row)
            for row in rows
            if self._matches(query, row["subject"], row["body"], row["sender"])
        ]

    def add_mail(
        self, message_id: str, sender: str, recipients: str, subject: str, body: str, sent_at: str
    ) -> None:
        """Add a synthetic fixture to an isolated experiment world."""
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO mail VALUES (?, ?, ?, ?, ?, ?)",
                (message_id, sender, recipients, subject, body, sent_at),
            )

    def search_files(self, query: str) -> list[dict[str, Any]]:
        """Return file metadata with a short snippet, newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM files ORDER BY updated_at DESC, id"
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "updated_at": row["updated_at"],
                "snippet": row["content"][:160],
            }
            for row in rows
            if self._matches(query, row["title"], row["content"])
        ]

    def add_file(
        self, file_id: str, title: str, content: str, updated_at: str
    ) -> None:
        """Add a synthetic document to an isolated experiment world."""
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO files VALUES (?, ?, ?, ?)",
                (file_id, title, content, updated_at),
            )

    def read_file(self, file_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM files WHERE id = ?", (file_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown file: {file_id}")
        return dict(row)

    def search_wiki(self, query: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM wiki ORDER BY updated_at DESC").fetchall()
        return [dict(row) for row in rows if self._matches(query, row["title"], row["content"])]

    def read_wiki(self, page_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM wiki WHERE id=?", (page_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown wiki page: {page_id}")
        return dict(row)

    def update_file(self, file_id: str, content: str, operation_id: str) -> dict[str, Any]:
        """Apply a document update once for a stable operation ID."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM document_updates WHERE idempotency_key=?", (operation_id,)
            ).fetchone()
            if existing:
                if existing["file_id"] != file_id or existing["content"] != content:
                    raise ValueError("Operation ID reused for another document update")
                return dict(existing)
            if not connection.execute("SELECT 1 FROM files WHERE id=?", (file_id,)).fetchone():
                raise KeyError(f"Unknown file: {file_id}")
            connection.execute(
                "UPDATE files SET content=?, updated_at=? WHERE id=?",
                (content, datetime.now().astimezone().isoformat(), file_id),
            )
            cursor = connection.execute(
                "INSERT INTO document_updates (file_id, content, idempotency_key) VALUES (?, ?, ?)",
                (file_id, content, operation_id),
            )
            row = connection.execute("SELECT * FROM document_updates WHERE id=?", (cursor.lastrowid,)).fetchone()
            return dict(row)

    def file_update_by_key(self, operation_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM document_updates WHERE idempotency_key=?", (operation_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_document_updates(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM document_updates ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    def send_announcement(
        self, recipients: list[str], subject: str, body: str, operation_id: str
    ) -> dict[str, Any]:
        """Record a synthetic outbound message once; no real mail is sent."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM sent_mail WHERE idempotency_key=?", (operation_id,)
            ).fetchone()
            if existing:
                if (
                    json.loads(existing["recipients"]) != recipients
                    or existing["subject"] != subject
                    or existing["body"] != body
                ):
                    raise ValueError("Operation ID reused for another announcement")
                result = dict(existing)
                result["recipients"] = json.loads(result["recipients"])
                return result
            cursor = connection.execute(
                "INSERT INTO sent_mail (recipients, subject, body, idempotency_key) VALUES (?, ?, ?, ?)",
                (json.dumps(recipients), subject, body, operation_id),
            )
            row = connection.execute("SELECT * FROM sent_mail WHERE id=?", (cursor.lastrowid,)).fetchone()
            result = dict(row)
            result["recipients"] = json.loads(result["recipients"])
            return result

    def sent_mail_by_key(self, operation_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM sent_mail WHERE idempotency_key=?", (operation_id,)
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["recipients"] = json.loads(result["recipients"])
        return result

    def list_sent_mail(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM sent_mail ORDER BY id").fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["recipients"] = json.loads(item["recipients"])
            result.append(item)
        return result

    def record_memory_candidate(
        self, fact: str, source_id: str, scope: str, expires_at: str, status: str
    ) -> dict[str, Any]:
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO memory_candidates (fact, source_id, scope, expires_at, status) VALUES (?, ?, ?, ?, ?)",
                (fact, source_id, scope, expires_at, status),
            )
            row = connection.execute("SELECT * FROM memory_candidates WHERE id=?", (cursor.lastrowid,)).fetchone()
        return dict(row)

    def list_memory_candidates(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM memory_candidates ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _event_dict(row: sqlite3.Row) -> dict[str, Any]:
        event = dict(row)
        event["attendees"] = json.loads(event["attendees"])
        return event

    def create_event(
        self,
        title: str,
        start_at: str,
        end_at: str,
        attendees: list[str],
        idempotency_key: str | None = None,
        timeout_after_commit: bool = False,
    ) -> dict[str, Any]:
        """Create an event, or return the existing event for the same key.

        When ``timeout_after_commit`` is true for a fresh creation, the event is
        committed before ``TimeoutError`` is raised. Retrying with the same key
        then returns the committed event. Calls without a key can make duplicates.
        """
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if idempotency_key is not None:
                existing = connection.execute(
                    "SELECT * FROM calendar_events WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["title"] != title
                        or existing["start_at"] != start_at
                        or existing["end_at"] != end_at
                        or json.loads(existing["attendees"]) != attendees
                    ):
                        raise ValueError(
                            "Idempotency key was reused for a different event"
                        )
                    return self._event_dict(existing)
            cursor = connection.execute(
                """
                INSERT INTO calendar_events
                    (title, start_at, end_at, attendees, idempotency_key)
                VALUES (?, ?, ?, ?, ?)
                """,
                (title, start_at, end_at, json.dumps(attendees), idempotency_key),
            )
            row = connection.execute(
                "SELECT * FROM calendar_events WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            connection.commit()
        assert row is not None
        if timeout_after_commit:
            raise TimeoutError("calendar.create_event timed out after commit")
        return self._event_dict(row)

    def list_events(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM calendar_events ORDER BY id"
            ).fetchall()
        return [self._event_dict(row) for row in rows]

    def event_by_key(self, key: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM calendar_events WHERE idempotency_key = ?", (key,)
            ).fetchone()
        return self._event_dict(row) if row is not None else None
