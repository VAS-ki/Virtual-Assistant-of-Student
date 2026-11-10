"""«Полка» — встроенные курсы, по которым можно учиться без загрузки своих конспектов.

Источники:
* library/catalog.json — лекции команды (лежат в репозитории, всегда доступны);
* eval/sources.json — лекции МФТИ, МИФИ, МГТУ, MIT, Harvard, Oxford, если их скачали
  командой python -m eval.fetch_sources (сами файлы в git не попадают).

При старте бота полка синхронизируется с базой: новые курсы разбираются и
добавляются, исчезнувшие из каталога — удаляются.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from bot.config import BASE_DIR, settings
from bot.db import LIBRARY_USER, Database
from bot.services.parsers import ParseError, chunk_units, file_type, parse_file

log = logging.getLogger(__name__)

LIBRARY_DIR = BASE_DIR / "library"
SOURCES_DIR = BASE_DIR / "eval" / "sources"


@dataclass
class Course:
    title: str                      # хранится как имя документа и видно в ссылках на источник
    files: list[tuple[str, Path]]   # (подпись лекции или "", путь к файлу)
    semester: int | None = None
    subject: str | None = None


def source_files(item: dict) -> list[tuple[str, Path]]:
    """Файлы источника из eval/sources.json: один файл или курс из нескольких лекций."""
    if "lectures" in item:
        return [(lec["title"], SOURCES_DIR / lec["file"]) for lec in item["lectures"]]
    return [("", SOURCES_DIR / item["file"])]


def catalog() -> list[Course]:
    courses = []
    own = LIBRARY_DIR / "catalog.json"
    if own.exists():
        for item in json.loads(own.read_text(encoding="utf-8")):
            courses.append(Course(
                f"{item['emoji']} {item['title']}", [("", LIBRARY_DIR / item["file"])],
                item.get("semester"), item.get("subject"),
            ))
    uni = BASE_DIR / "eval" / "sources.json"
    if settings.library_uni_lectures and uni.exists():
        for item in json.loads(uni.read_text(encoding="utf-8")):
            files = [(label, path) for label, path in source_files(item) if path.exists()]
            if files:
                name = item.get("short", item["title"])
                courses.append(Course(
                    f"🎓 {item['university']} · {name}", files,
                    item.get("semester"), item.get("subject"),
                ))
    return courses


def parse_course(course: Course) -> tuple[int, list[tuple[str, str]]]:
    """Разбирает все лекции курса; адрес фрагмента — «лекция, стр. N»."""
    units_total, chunks = 0, []
    for label, path in course.files:
        try:
            units = parse_file(path.name, path.read_bytes())
        except ParseError as exc:
            log.warning("Лекция %s не разобрана: %s", path.name, exc)
            continue
        units_total += len(units)
        for loc, text in chunk_units(units, settings.chunk_chars, settings.chunk_overlap):
            chunks.append((f"{label}, {loc}" if label else loc, text))
    return units_total, chunks


async def sync(db: Database) -> int:
    """Приводит полку в базе к каталогу. Возвращает число курсов на полке."""
    await db.touch_user(LIBRARY_USER, "library", "Полка ВАСи")
    wanted = {c.title: c for c in catalog()}
    existing = {d.filename: d for d in await db.list_library()}

    for title, doc in existing.items():
        if title not in wanted:
            await db.delete_document(LIBRARY_USER, doc.id)
            log.info("С полки убран курс: %s", title)

    for title, course in wanted.items():
        if title in existing:
            doc = existing[title]
            if (doc.semester, doc.subject) != (course.semester, course.subject):
                await db.set_library_meta(doc.id, course.semester, course.subject)
            continue
        units, chunks = await asyncio.to_thread(parse_course, course)
        if not chunks:
            log.warning("Курс «%s» пустой — пропускаю", title)
            continue
        kind = file_type(course.files[0][1].name)
        await db.add_document(
            LIBRARY_USER, title, kind, units, chunks, course.semester, course.subject
        )
        log.info("На полку добавлен курс: %s (%d фрагментов)", title, len(chunks))
    return len(await db.list_library())
