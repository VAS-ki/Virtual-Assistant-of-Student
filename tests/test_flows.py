"""Сквозной тест сценариев без доступа к Telegram (фейковая сессия Bot API).

Запуск из корня проекта:  python -m tests.test_flows
"""
from __future__ import annotations

import asyncio
import datetime as dt
import itertools
import tempfile
from pathlib import Path
from typing import Any, AsyncGenerator

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import EditMessageText, GetFile, SendMessage, TelegramMethod
from aiogram.types import CallbackQuery, Chat, Document, File, Message, Update, User

from bot import texts as t
from bot.db import Chunk, Database
from bot.handlers import setup_routers
from bot.handlers.quiz import stars
from bot.middlewares import UserMiddleware
from bot.services import library
from bot.services.agents import NOT_STUDY, ExamAgent, GeneralAgent, QAAgent, SummaryAgent

ROOT = Path(__file__).resolve().parent.parent
LECTURE = ROOT / "tests" / "fixtures" / "lecture.md"
NOTES = ROOT / "tests" / "fixtures" / "my_notes.md"
USER = User(id=42, is_bot=False, first_name="Тест")
CHAT = Chat(id=42, type="private")
NOW = dt.datetime.now()


class FakeSession(BaseSession):
    """Записывает исходящие запросы и возвращает правдоподобные ответы."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[TelegramMethod] = []
        self._ids = itertools.count(1000)
        self.payload = LECTURE            # какой файл «скачается» при следующей загрузке

    async def close(self) -> None:
        pass

    async def make_request(self, bot: Bot, method: TelegramMethod, timeout: int | None = None) -> Any:
        self.sent.append(method)
        if isinstance(method, (SendMessage, EditMessageText)):
            return Message(message_id=next(self._ids), date=NOW, chat=CHAT,
                           text=method.text, from_user=USER).as_(bot)
        if isinstance(method, GetFile):
            return File(file_id=method.file_id, file_unique_id="u", file_path="docs/file")
        return True

    async def stream_content(self, url: str, headers=None, timeout: int = 30,
                             chunk_size: int = 65536, raise_for_status: bool = True,
                             ) -> AsyncGenerator[bytes, None]:
        yield self.payload.read_bytes()


class FakeGigaChat:
    """Заглушка GigaChat для агента общих знаний: сеть не нужна."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    async def chat(self, messages, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        question = messages[-1]["content"].lower()
        if "столиц" in question:
            return NOT_STUDY
        return "Бинарный поиск делит отсортированный массив пополам на каждом шаге."


class Harness:
    def __init__(self, dp: Dispatcher, bot: Bot, session: FakeSession) -> None:
        self.dp, self.bot, self.session = dp, bot, session
        self._ids = itertools.count(1)

    async def text(self, text: str) -> list[str]:
        msg = Message(message_id=next(self._ids), date=NOW, chat=CHAT, from_user=USER, text=text)
        return await self._feed(Update(update_id=next(self._ids), message=msg))

    async def document(self, name: str, path: Path = LECTURE) -> list[str]:
        self.session.payload = path
        doc = Document(file_id="f1", file_unique_id="f1", file_name=name, file_size=10_000)
        msg = Message(message_id=next(self._ids), date=NOW, chat=CHAT, from_user=USER, document=doc)
        return await self._feed(Update(update_id=next(self._ids), message=msg))

    async def callback(self, data: str) -> list[str]:
        msg = Message(message_id=next(self._ids), date=NOW, chat=CHAT, from_user=USER, text="…")
        cb = CallbackQuery(id=str(next(self._ids)), from_user=USER, chat_instance="c",
                           message=msg, data=data)
        return await self._feed(Update(update_id=next(self._ids), callback_query=cb))

    async def _feed(self, update: Update) -> list[str]:
        start = len(self.session.sent)
        await self.dp.feed_update(self.bot, update)
        return [m.text for m in self.session.sent[start:] if isinstance(m, (SendMessage, EditMessageText))]

    def last_markup(self):
        for m in reversed(self.session.sent):
            if isinstance(m, (SendMessage, EditMessageText)) and m.reply_markup is not None:
                return m.reply_markup
        return None


def check(cond: bool, label: str) -> None:
    print(("  ✅ " if cond else "  ❌ ") + label)
    if not cond:
        raise AssertionError(label)


async def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    db = Database(tmp / "test.db")
    await db.connect()
    # В тесте подключаем только курсы команды — без скачанных лекций вузов
    full_catalog = library.catalog
    library.catalog = lambda: [c for c in full_catalog() if c.files[0][1].parent == library.LIBRARY_DIR]
    await library.sync(db)
    llm = FakeGigaChat(enabled=False)
    session = FakeSession()
    bot = Bot("123456:TEST", session=session)
    dp = Dispatcher(storage=MemoryStorage())
    dp["db"] = db
    dp["qa_agent"] = QAAgent(llm)
    dp["summary_agent"] = SummaryAgent(llm)
    dp["exam_agent"] = ExamAgent(llm)
    dp["general_agent"] = GeneralAgent(FakeGigaChat())
    dp.message.middleware(UserMiddleware(db))
    dp.callback_query.middleware(UserMiddleware(db))
    dp.include_router(setup_routers())
    h = Harness(dp, bot, session)
    try:
        await scenarios(h, db)
    finally:
        await db.close()


async def library_id(db: Database, title_part: str) -> int:
    return next(d.id for d in await db.list_library() if title_part in d.filename)


async def scenarios(h: Harness, db: Database) -> None:
    print("Старт, курс и семестр")
    out = await h.text("/start")
    check("ВАСь" in out[0] and "4 курсов" in out[0], "/start приветствует и показывает курсы")
    check(len(out) > 1 and "на каком ты курсе" in out[1], "первый запуск: бот спрашивает курс")
    out = await h.callback("prof:year:1")
    check("семестр" in out[0], "после курса — вопрос о семестре")
    out = await h.callback("prof:term:1")
    check("1 курс, осенний семестр" in out[0], "курс и семестр запомнены")
    out = await h.text("/start")
    check(len(out) == 1, "при повторном /start курс уже не спрашивается")
    out = await h.text(t.BTN_HELP)
    check("Как пользоваться" in out[0], "кнопка помощи")

    print("Курсы по уровню")
    out = await h.text(t.BTN_SHELF)
    check("до этого семестра: 3" in out[0] and "ещё 1" in out[0], "курс 3-го семестра скрыт от первокурсника")
    out = await h.text("За сколько работает бинарный поиск?")
    joined = "\n".join(out)
    check("Алгоритмы" not in joined, "первокурснику не отвечают по курсу старшего семестра")
    out = await h.callback("shelf:1")
    check("Все курсы" in out[0], "курсы старших семестров можно открыть явно")
    out = await h.callback("prof:start:0")
    out = await h.callback("prof:year:2")
    out = await h.callback("prof:term:3")
    check("2 курс, осенний семестр" in out[0], "семестр можно сменить")
    out = await h.text("За сколько работает бинарный поиск?")
    joined = "\n".join(out)
    check("log n" in joined and "Алгоритмы" in joined, "второкурснику — ответ по курсу алгоритмов")

    print("Самопроверка по сложности")
    out = await h.callback("doc:quiz:0")
    check(any("от простых к сложным" in o for o in out), "предупреждение о порядке вопросов")
    levels = []
    for _ in range(6):
        # Эталон предыдущего ответа тоже может содержать слово «сложность».
        q = next((o for o in out if o.startswith("<b>Вопрос ")), None)
        if not q:
            break
        scale = q.splitlines()[0].split(" · сложность ")[-1]
        assert scale in {"●" * i + "○" * (5 - i) for i in range(1, 6)}, scale
        levels.append(scale.count("●"))
        out = await h.text(t.BTN_SKIP)
    check(len(levels) >= 3 and levels == sorted(levels), "вопросы идут по возрастанию сложности")
    await h.text(t.BTN_FINISH_QUIZ)

    mixed = [Chunk(i, i, "курс.md", f"раздел {i}", "Определитель — это число, которое ставится "
                   "в соответствие квадратной матрице и меняет знак при перестановке строк. " * 3,
                   semester=sem, position=pos)
             for i, (sem, pos) in enumerate([(5, 0.5), (1, 0.9), (3, 0.1), (1, 0.0), (7, 1.0), (3, 0.8)])]
    questions = await ExamAgent(FakeGigaChat(enabled=False)).generate(mixed, 6)
    difficulties = [q.difficulty for q in questions]
    check(difficulties == sorted(difficulties) and difficulties[0] < 2 < difficulties[-1],
          "вопросы разных семестров отсортированы от простых к сложным")
    check(stars(1.0) == "●○○○○" and stars(3.0) == "●●○○○" and stars(7.9) == "●●●●○", "звёзды сложности")

    print("Курсы: учимся без загрузки")
    out = await h.text(t.BTN_SHELF)
    check("Курсы" in out[0], "раздел курсов открывается")
    linalg = await library_id(db, "Линейная алгебра")
    out = await h.callback(f"scope:doc:{linalg}")
    check("Линейная алгебра" in out[0], "выбран курс")
    out = await h.text("Чему равен определитель матрицы 2 на 2?")
    check("ad − bc" in "\n".join(out), "ответ по выбранной теме")
    out = await h.text("Сформулируй второй закон Ньютона")
    check(any(t.ASK_GENERAL_NOTE in o for o in out), "вне темы курса → ответ GigaChat с пометкой")
    python = await library_id(db, "Python")
    await h.callback(f"scope:doc:{python}")
    out = await h.text("Как написать бинарный поиск?")
    joined = "\n".join(out)
    check(t.ASK_GENERAL_NOTE in joined and "пополам" in joined, "бинарный поиск в курсе Python → GigaChat")
    check("Источники" not in joined, "у ответа GigaChat нет выдуманных источников")
    await h.callback(f"scope:doc:{linalg}")
    out = await h.callback(f"doc:summary:{linalg}")
    check(any("Краткий конспект: " in o for o in out), "конспект по курсу")
    out = await h.callback(f"doc:quiz:{linalg}")
    check(any("Вопрос 1 из" in o for o in out), "самопроверка по курсу")
    out = await h.text(t.BTN_FINISH_QUIZ)
    check("завершена" in out[0], "досрочное завершение")
    out = await h.callback("scope:mine:0")
    check("нет своих материалов" in out[0], "«только мои» без загрузок — подсказка")
    out = await h.callback(f"doc:delete:{linalg}")
    check(len(await db.list_library()) == 4, "встроенный курс нельзя удалить")

    print("Загрузка")
    out = await h.text(t.BTN_UPLOAD)
    check("Пришли файл" in out[0], "приглашение загрузить файл")
    out = await h.text("просто текст")
    check("Жду файл" in out[0], "текст вместо файла не ломает сценарий")
    out = await h.document("virus.exe")
    check("не поддерживается" in out[0], "неподдерживаемый формат отклонён")
    out = await h.document("lecture.md")
    check(any("загружен" in o for o in out), "файл загружен и разобран")
    check(await db.get_scope(USER.id) == "all", "после загрузки тема сброшена на «всё сразу»")
    out = await h.document("lecture.md")
    check("уже загружен" in out[0], "дубликат распознан")
    out = await h.text(t.BTN_CANCEL)
    check("отменено" in out[0], "отмена сценария")

    print("Приоритет своих конспектов")
    out = await h.document("my_notes.md", NOTES)
    check(any("загружен" in o for o in out), "второй файл загружен")
    out = await h.text("Как работает бинарный поиск?")
    joined = "\n".join(out)
    first_source = joined.split("Источники:</b>")[-1].strip().splitlines()[0]
    check(first_source.split("] ", 1)[-1].startswith(("my_notes.md", "lecture.md")),
          "в режиме «всё» первым идёт свой конспект, а не курс")
    out = await h.text("Что такое определитель матрицы?")
    check("Линейная алгебра" in "\n".join(out), "тема, которой нет в конспекте, — из курса")
    notes_id = next(d.id for d in await db.list_documents(USER.id) if d.filename == "my_notes.md")
    await h.callback(f"doc:delete:{notes_id}")

    print("Вопросы по своим материалам")
    out = await h.callback("scope:mine:0")
    check("только мои материалы" in out[0], "тема: только мои материалы")
    out = await h.text("За сколько работает бинарный поиск?")
    joined = "\n".join(out)
    check("log n" in joined and "lecture.md, раздел 2" in joined, "ответ со ссылкой на свой файл")
    out = await h.text("Какая столица Австралии?")
    check("нет ответа" in out[-1], "честный отказ вне материала")
    rows = await db.conn.execute_fetchall("SELECT id FROM history WHERE intent='qa' ORDER BY id")
    out = await h.callback(f"rate:{rows[0][0]}:5")
    check("5/5" in out[0], "оценка полезности сохранена")

    print("Конспект и самопроверка")
    out = await h.text("сделай конспект")
    check("По какому материалу" in out[0], "маршрутизатор → конспект")
    doc_id = (await db.list_documents(USER.id))[0].id
    out = await h.callback(f"doc:summary:{doc_id}")
    check(any("Краткий конспект: lecture.md" in o for o in out), "конспект по своему файлу")
    out = await h.text(t.BTN_QUIZ)
    check("самопроверки" in out[0], "выбор материала")
    out = await h.callback(f"doc:quiz:{doc_id}")
    check(any("Вопрос 1 из" in o for o in out), "первый вопрос задан")
    out = await h.text("не знаю")
    check(any(v in out[0] for v in (t.QUIZ_RIGHT, t.QUIZ_PARTIAL, t.QUIZ_WRONG)), "ответ проверен")
    out = await h.text(t.BTN_SKIP)
    check("пропущен" in out[0], "пропуск вопроса")
    out = await h.text(t.BTN_FINISH_QUIZ)
    check("завершена" in out[0], "досрочное завершение")
    out = await h.text(t.BTN_WEAK)
    check("повторить" in out[0], "слабые темы найдены")

    print("Материалы и прочее")
    out = await h.text(t.BTN_MATERIALS)
    check("lecture.md" in out[0], "список материалов")
    out = await h.callback(f"doc:delete:{doc_id}")
    check("удалён" in out[0], "удаление материала")
    out = await h.callback(f"doc:summary:{doc_id}")
    check("не найден" in out[0], "устаревшая кнопка не ломает бота")
    out = await h.text("/stats")
    check("Статистика" in out[0], "статистика")

    print("\nВсе сценарии пройдены ✅")


if __name__ == "__main__":
    asyncio.run(main())
