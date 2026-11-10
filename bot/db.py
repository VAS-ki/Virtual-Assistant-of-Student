"""Хранилище SQLite: пользователи, материалы, фрагменты, история, оценки."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import aiosqlite

log = logging.getLogger(__name__)

LIBRARY_USER = 0            # владелец встроенной «полки» курсов, доступной всем
SCOPE_ALL = "all"           # мои конспекты + вся полка
SCOPE_MINE = "mine"         # только мои конспекты
DOC_COLUMNS = "id, user_id, filename, file_type, units, chunks, created_at, semester, subject"


def semester_label(semester: int | None) -> str:
    """7 → «4 курс, осенний семестр». Магистратура — курсы 5 и 6."""
    if not semester:
        return "не указан"
    year, term = (semester + 1) // 2, "осенний" if semester % 2 else "весенний"
    year_name = f"{year} курс" if year <= 4 else f"{year - 4} курс магистратуры"
    return f"{year_name}, {term} семестр"

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY,
    username    TEXT,
    full_name   TEXT,
    created_at  REAL NOT NULL,
    last_seen   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename    TEXT NOT NULL,
    file_type   TEXT NOT NULL,
    units       INTEGER NOT NULL,
    chunks      INTEGER NOT NULL,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    user_id     INTEGER NOT NULL,
    idx         INTEGER NOT NULL,
    location    TEXT NOT NULL,
    text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunks_user ON chunks(user_id);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL,
    intent      TEXT NOT NULL,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    grounded    INTEGER NOT NULL DEFAULT 1,
    latency_ms  INTEGER NOT NULL DEFAULT 0,
    rating      INTEGER,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_history_user ON history(user_id);

CREATE TABLE IF NOT EXISTS quiz_results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL,
    doc_id      INTEGER,
    topic       TEXT NOT NULL,
    question    TEXT NOT NULL,
    user_answer TEXT NOT NULL,
    score       REAL NOT NULL,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_quiz_user ON quiz_results(user_id);
"""


@dataclass
class Document:
    id: int
    user_id: int
    filename: str
    file_type: str
    units: int
    chunks: int
    created_at: float
    semester: int | None = None     # в каком семестре обычно проходят курс (для полки)
    subject: str | None = None

    @property
    def is_library(self) -> bool:
        return self.user_id == LIBRARY_USER


@dataclass
class Chunk:
    id: int
    doc_id: int
    filename: str
    location: str
    text: str
    own: bool = False       # фрагмент из материалов самого студента (а не со встроенных курсов)
    semester: int | None = None     # семестр курса, из которого фрагмент
    position: float = 0.0           # место в курсе: 0 — начало, 1 — конец (поздние темы сложнее)

    @property
    def difficulty(self) -> float:
        """Сложность для ранжирования вопросов: семестр курса + продвинутость темы в нём."""
        return (self.semester or 1) + 0.9 * self.position

    @property
    def source(self) -> str:
        return f"{self.filename}, {self.location}"


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA)
        await self._migrate()
        await self._conn.commit()
        log.info("База данных подключена: %s", self.path)

    async def _migrate(self) -> None:
        cur = await self.conn.execute("PRAGMA table_info(users)")
        columns = {r["name"] for r in await cur.fetchall()}
        if "scope" not in columns:
            await self.conn.execute(
                f"ALTER TABLE users ADD COLUMN scope TEXT NOT NULL DEFAULT '{SCOPE_ALL}'"
            )
        if "semester" not in columns:
            await self.conn.execute("ALTER TABLE users ADD COLUMN semester INTEGER")
        cur = await self.conn.execute("PRAGMA table_info(documents)")
        doc_columns = {r["name"] for r in await cur.fetchall()}
        for name, kind in (("semester", "INTEGER"), ("subject", "TEXT")):
            if name not in doc_columns:
                await self.conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {kind}")

    async def close(self) -> None:
        if self._conn:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("База данных не подключена")
        return self._conn

    # --- пользователи -------------------------------------------------
    async def touch_user(self, user_id: int, username: str | None, full_name: str) -> None:
        now = time.time()
        await self.conn.execute(
            """INSERT INTO users (id, username, full_name, created_at, last_seen)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET username = excluded.username,
                   full_name = excluded.full_name, last_seen = excluded.last_seen""",
            (user_id, username, full_name, now, now),
        )
        await self.conn.commit()

    async def get_scope(self, user_id: int) -> str:
        cur = await self.conn.execute("SELECT scope FROM users WHERE id = ?", (user_id,))
        row = await cur.fetchone()
        return row["scope"] if row else SCOPE_ALL

    async def get_semester(self, user_id: int) -> int | None:
        cur = await self.conn.execute("SELECT semester FROM users WHERE id = ?", (user_id,))
        row = await cur.fetchone()
        return row["semester"] if row else None

    async def set_semester(self, user_id: int, semester: int) -> None:
        await self.conn.execute("UPDATE users SET semester = ? WHERE id = ?", (semester, user_id))
        await self.conn.commit()

    async def set_scope(self, user_id: int, scope: str) -> None:
        await self.conn.execute("UPDATE users SET scope = ? WHERE id = ?", (scope, user_id))
        await self.conn.commit()

    # --- материалы ----------------------------------------------------
    async def add_document(
        self, user_id: int, filename: str, file_type: str, units: int,
        chunks: list[tuple[str, str]], semester: int | None = None, subject: str | None = None,
    ) -> int:
        cur = await self.conn.execute(
            "INSERT INTO documents (user_id, filename, file_type, units, chunks, created_at,"
            " semester, subject) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, filename, file_type, units, len(chunks), time.time(), semester, subject),
        )
        doc_id = cur.lastrowid
        await self.conn.executemany(
            "INSERT INTO chunks (doc_id, user_id, idx, location, text) VALUES (?, ?, ?, ?, ?)",
            [(doc_id, user_id, i, loc, text) for i, (loc, text) in enumerate(chunks)],
        )
        await self.conn.commit()
        return int(doc_id)

    async def list_documents(self, user_id: int) -> list[Document]:
        cur = await self.conn.execute(
            f"SELECT {DOC_COLUMNS} FROM documents WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,),
        )
        return [Document(**dict(r)) for r in await cur.fetchall()]

    async def list_library(self, max_semester: int | None = None) -> list[Document]:
        """Встроенные курсы. С max_semester — только те, что проходят не позже этого семестра."""
        sql = f"SELECT {DOC_COLUMNS} FROM documents WHERE user_id = ?"
        params: tuple = (LIBRARY_USER,)
        if max_semester:
            sql += " AND (semester IS NULL OR semester <= ?)"
            params = (LIBRARY_USER, max_semester)
        cur = await self.conn.execute(sql + " ORDER BY COALESCE(semester, 0), subject, id", params)
        return [Document(**dict(r)) for r in await cur.fetchall()]

    async def set_library_meta(self, doc_id: int, semester: int | None, subject: str | None) -> None:
        await self.conn.execute(
            "UPDATE documents SET semester = ?, subject = ? WHERE id = ? AND user_id = ?",
            (semester, subject, doc_id, LIBRARY_USER),
        )
        await self.conn.commit()

    async def available_documents(self, user_id: int) -> list[Document]:
        """Свои материалы (сначала) и курсы своего уровня."""
        return await self.list_documents(user_id) + await self.list_library(
            await self.get_semester(user_id)
        )

    async def get_document(self, user_id: int, doc_id: int) -> Document | None:
        """Документ пользователя или курс с полки."""
        cur = await self.conn.execute(
            f"SELECT {DOC_COLUMNS} FROM documents WHERE user_id IN (?, ?) AND id = ?",
            (user_id, LIBRARY_USER, doc_id),
        )
        row = await cur.fetchone()
        return Document(**dict(row)) if row else None

    async def delete_document(self, user_id: int, doc_id: int) -> bool:
        cur = await self.conn.execute(
            "DELETE FROM documents WHERE user_id = ? AND id = ?", (user_id, doc_id)
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def get_chunks(self, user_id: int, doc_id: int | None = None) -> list[Chunk]:
        sql = (
            "SELECT c.id, c.doc_id, d.filename, c.location, c.text, d.semester,"
            " CAST(c.idx AS REAL) / MAX(d.chunks - 1, 1) AS position"
            " FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.user_id = ?"
        )
        params: tuple = (user_id,)
        if doc_id is not None:
            sql += " AND c.doc_id = ?"
            params = (user_id, doc_id)
        sql += " ORDER BY c.doc_id, c.idx"
        cur = await self.conn.execute(sql, params)
        return [Chunk(**dict(r)) for r in await cur.fetchall()]

    async def chunks_for_scope(self, user_id: int, scope: str) -> list[Chunk]:
        """Фрагменты, по которым отвечаем: всё / только мои / один курс («doc:<id>»)."""
        own = await self.get_chunks(user_id)
        for c in own:
            c.own = True
        if scope == SCOPE_MINE:
            return own
        if scope.startswith("doc:"):
            doc = await self.get_document(user_id, int(scope[4:]))
            if doc:
                return [c for c in own if c.doc_id == doc.id] or await self.get_chunks(doc.user_id, doc.id)
        # «Всё сразу»: свои материалы + курсы не старше текущего семестра студента,
        # чтобы первокурснику не попадали темы старших курсов
        allowed = {d.id for d in await self.list_library(await self.get_semester(user_id))}
        return own + [c for c in await self.get_chunks(LIBRARY_USER) if c.doc_id in allowed]

    # --- история и оценки ---------------------------------------------
    async def add_history(
        self, user_id: int, intent: str, question: str, answer: str,
        grounded: bool, latency_ms: int,
    ) -> int:
        cur = await self.conn.execute(
            "INSERT INTO history (user_id, intent, question, answer, grounded, latency_ms, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, intent, question, answer, int(grounded), latency_ms, time.time()),
        )
        await self.conn.commit()
        return int(cur.lastrowid)

    async def set_rating(self, user_id: int, history_id: int, rating: int) -> bool:
        cur = await self.conn.execute(
            "UPDATE history SET rating = ? WHERE id = ? AND user_id = ?",
            (rating, history_id, user_id),
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def recent_dialog(self, user_id: int, limit: int = 3) -> list[tuple[str, str]]:
        cur = await self.conn.execute(
            "SELECT question, answer FROM history WHERE user_id = ? AND intent = 'qa'"
            " ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        )
        rows = await cur.fetchall()
        return [(r["question"], r["answer"]) for r in reversed(rows)]

    # --- самопроверка -------------------------------------------------
    async def add_quiz_result(
        self, user_id: int, doc_id: int | None, topic: str, question: str,
        user_answer: str, score: float,
    ) -> None:
        await self.conn.execute(
            "INSERT INTO quiz_results (user_id, doc_id, topic, question, user_answer, score, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, doc_id, topic, question, user_answer, score, time.time()),
        )
        await self.conn.commit()

    async def weak_topics(self, user_id: int, limit: int = 5) -> list[tuple[str, float, int]]:
        cur = await self.conn.execute(
            "SELECT topic, AVG(score) AS avg_score, COUNT(*) AS n FROM quiz_results"
            " WHERE user_id = ? GROUP BY topic HAVING avg_score < 0.7"
            " ORDER BY avg_score ASC, n DESC LIMIT ?",
            (user_id, limit),
        )
        return [(r["topic"], float(r["avg_score"]), int(r["n"])) for r in await cur.fetchall()]

    # --- метрики ------------------------------------------------------
    async def stats(self) -> dict[str, float]:
        week = 7 * 24 * 3600
        now = time.time()

        async def scalar(sql: str, params: tuple = ()) -> float:
            cur = await self.conn.execute(sql, params)
            row = await cur.fetchone()
            return float(row[0] or 0) if row else 0.0

        users = await scalar("SELECT COUNT(*) FROM users WHERE id != ?", (LIBRARY_USER,))
        returned = await scalar(
            "SELECT COUNT(*) FROM users WHERE id != ? AND last_seen - created_at >= ?",
            (LIBRARY_USER, week),
        )
        return {
            "users": users,
            "documents": await scalar(
                "SELECT COUNT(*) FROM documents WHERE user_id != ?", (LIBRARY_USER,)
            ),
            "library": await scalar(
                "SELECT COUNT(*) FROM documents WHERE user_id = ?", (LIBRARY_USER,)
            ),
            "requests": await scalar("SELECT COUNT(*) FROM history"),
            "requests_week": await scalar(
                "SELECT COUNT(*) FROM history WHERE created_at >= ?", (now - week,)
            ),
            "active_week": await scalar(
                "SELECT COUNT(DISTINCT user_id) FROM history WHERE created_at >= ?", (now - week,)
            ),
            "avg_rating": await scalar("SELECT AVG(rating) FROM history WHERE rating IS NOT NULL"),
            "ratings": await scalar("SELECT COUNT(rating) FROM history"),
            "grounded_share": await scalar(
                "SELECT AVG(grounded) FROM history WHERE intent = 'qa'"
            ),
            "p95_latency_ms": await self._p95_latency(),
            "retention_week": returned / users if users else 0.0,
        }

    async def _p95_latency(self) -> float:
        cur = await self.conn.execute(
            "SELECT latency_ms FROM history WHERE intent = 'qa' ORDER BY latency_ms"
        )
        values = [r[0] for r in await cur.fetchall()]
        if not values:
            return 0.0
        return float(values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))])
