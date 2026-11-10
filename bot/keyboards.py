"""Reply- и Inline-клавиатуры."""
from __future__ import annotations

from aiogram.filters.callback_data import CallbackData
from aiogram.types import InlineKeyboardMarkup, ReplyKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder, ReplyKeyboardBuilder

from bot import texts as t
from bot.db import Document


class DocAction(CallbackData, prefix="doc"):
    action: str          # summary | quiz | delete | topic
    doc_id: int          # 0 — все материалы


class Scope(CallbackData, prefix="scope"):
    kind: str            # all | mine | doc
    doc_id: int = 0

    @property
    def value(self) -> str:
        """Значение темы, как оно хранится в users.scope."""
        return f"doc:{self.doc_id}" if self.kind == "doc" else self.kind


class Profile(CallbackData, prefix="prof"):
    step: str            # year | term
    value: int


class Shelf(CallbackData, prefix="shelf"):
    show_all: int        # 1 — показать и курсы старших семестров


class Rate(CallbackData, prefix="rate"):
    history_id: int
    value: int


def main_menu() -> ReplyKeyboardMarkup:
    kb = ReplyKeyboardBuilder()
    kb.button(text=t.BTN_ASK)
    kb.button(text=t.BTN_SHELF)
    kb.button(text=t.BTN_UPLOAD)
    kb.button(text=t.BTN_SUMMARY)
    kb.button(text=t.BTN_QUIZ)
    kb.button(text=t.BTN_MATERIALS)
    kb.button(text=t.BTN_WEAK)
    kb.button(text=t.BTN_HELP)
    kb.adjust(2, 2, 2, 2)
    return kb.as_markup(resize_keyboard=True, input_field_placeholder="Задай вопрос по материалам…")


def cancel_menu() -> ReplyKeyboardMarkup:
    kb = ReplyKeyboardBuilder()
    kb.button(text=t.BTN_SHELF)
    kb.button(text=t.BTN_CANCEL)
    kb.adjust(2)
    return kb.as_markup(resize_keyboard=True)


def quiz_menu() -> ReplyKeyboardMarkup:
    kb = ReplyKeyboardBuilder()
    kb.button(text=t.BTN_SKIP)
    kb.button(text=t.BTN_FINISH_QUIZ)
    kb.adjust(2)
    return kb.as_markup(resize_keyboard=True, input_field_placeholder="Твой ответ…")


def _short(name: str, limit: int = 45) -> str:
    return name if len(name) <= limit else name[: limit - 1] + "…"


def _label(doc: Document, action: str) -> str:
    if action == "delete":
        return "🗑 " + _short(doc.filename)
    # у курсов с полки эмодзи уже в названии, свои файлы помечаем отдельно
    return _short(doc.filename) if doc.is_library else "📄 " + _short(doc.filename)


def documents(docs: list[Document], action: str, with_all: bool = False) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    if with_all and len(docs) > 1:
        kb.button(text=t.BTN_ALL_DOCS, callback_data=DocAction(action=action, doc_id=0))
    for d in docs:
        kb.button(text=_label(d, action), callback_data=DocAction(action=action, doc_id=d.id))
    kb.adjust(1)
    return kb.as_markup()


def course_label(doc: Document) -> str:
    level = f" · {doc.semester} сем." if doc.semester else ""
    return _short(doc.filename, 48 - len(level)) + level


def shelf(
    library: list[Document], has_own: bool, profile_label: str, hidden: int, show_all: bool,
) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text=t.BTN_SCOPE_ALL, callback_data=Scope(kind="all"))
    if has_own:
        kb.button(text=t.BTN_SCOPE_MINE, callback_data=Scope(kind="mine"))
    for d in library:
        kb.button(text=course_label(d), callback_data=Scope(kind="doc", doc_id=d.id))
    if show_all:
        kb.button(text=t.BTN_SHOW_MY_LEVEL, callback_data=Shelf(show_all=0))
    elif hidden:
        kb.button(text=t.BTN_SHOW_ALL_COURSES, callback_data=Shelf(show_all=1))
    kb.button(text=t.BTN_PROFILE.format(label=profile_label), callback_data=Profile(step="start", value=0))
    kb.adjust(1)
    return kb.as_markup()


def years() -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    for i, label in enumerate(t.YEAR_LABELS, start=1):
        kb.button(text=label, callback_data=Profile(step="year", value=i))
    kb.adjust(2)
    return kb.as_markup()


def terms(year: int) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text=t.BTN_TERM_FALL, callback_data=Profile(step="term", value=2 * year - 1))
    kb.button(text=t.BTN_TERM_SPRING, callback_data=Profile(step="term", value=2 * year))
    kb.adjust(2)
    return kb.as_markup()


def topic_actions(doc_id: int) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    kb.button(text=t.BTN_TOPIC_SUMMARY, callback_data=DocAction(action="summary", doc_id=doc_id))
    kb.button(text=t.BTN_TOPIC_QUIZ, callback_data=DocAction(action="quiz", doc_id=doc_id))
    kb.adjust(2)
    return kb.as_markup()


def rating(history_id: int) -> InlineKeyboardMarkup:
    kb = InlineKeyboardBuilder()
    for v in range(1, 6):
        kb.button(text=f"{v}⭐", callback_data=Rate(history_id=history_id, value=v))
    kb.adjust(5)
    return kb.as_markup()
