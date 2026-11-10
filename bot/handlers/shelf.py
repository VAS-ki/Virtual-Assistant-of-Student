"""«Курсы»: выбор темы, курс и семестр студента, курсы старших семестров."""
from __future__ import annotations

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from bot import keyboards as kb
from bot import texts as t
from bot.db import SCOPE_ALL, SCOPE_MINE, Database, semester_label
from bot.handlers.utils import esc

router = Router(name="shelf")


async def scope_name(db: Database, user_id: int, scope: str) -> str:
    if scope == SCOPE_MINE:
        return t.SCOPE_MINE_NAME
    if scope.startswith("doc:"):
        doc = await db.get_document(user_id, int(scope[4:]))
        if doc:
            return doc.filename
    return t.SCOPE_ALL_NAME


async def shelf_view(db: Database, user_id: int, show_all: bool) -> tuple[str, object]:
    semester = await db.get_semester(user_id)
    every = await db.list_library()
    mine = await db.list_library(semester)
    library = every if show_all else mine
    own = await db.list_documents(user_id)
    level = semester_label(semester)
    if show_all:
        text = t.SHELF_ALL_TITLE.format(level=level)
    else:
        hidden = t.SHELF_HIDDEN.format(n=len(every) - len(mine)) if len(every) > len(mine) else ""
        text = t.SHELF_TITLE.format(
            scope=esc(await scope_name(db, user_id, await db.get_scope(user_id))),
            level=level, n=len(mine), hidden=hidden, upload=t.BTN_UPLOAD,
        )
    markup = kb.shelf(library, bool(own), level, len(every) - len(mine), show_all)
    return text, markup


@router.message(Command("courses"))
@router.message(F.text == t.BTN_SHELF)
async def show_shelf(message: Message, state: FSMContext, db: Database) -> None:
    await state.clear()
    user_id = message.from_user.id
    if not await db.list_library() and not await db.list_documents(user_id):
        await message.answer(t.SHELF_EMPTY.format(upload=t.BTN_UPLOAD), reply_markup=kb.main_menu())
        return
    text, markup = await shelf_view(db, user_id, show_all=False)
    await message.answer(text, reply_markup=markup)


@router.callback_query(kb.Shelf.filter())
async def toggle_shelf(callback: CallbackQuery, callback_data: kb.Shelf, db: Database) -> None:
    await callback.answer()
    if callback.message:
        text, markup = await shelf_view(db, callback.from_user.id, bool(callback_data.show_all))
        await callback.message.edit_text(text, reply_markup=markup)


@router.callback_query(kb.Scope.filter())
async def pick_scope(callback: CallbackQuery, callback_data: kb.Scope, db: Database) -> None:
    user_id = callback.from_user.id
    scope = callback_data.value
    await callback.answer()
    if not callback.message:
        return
    if scope == SCOPE_MINE and not await db.list_documents(user_id):
        await callback.message.edit_text(t.SCOPE_MINE_EMPTY.format(upload=t.BTN_UPLOAD))
        return
    markup = None
    if scope.startswith("doc:"):
        doc = await db.get_document(user_id, int(scope[4:]))
        if not doc:
            await callback.message.edit_text(t.MATERIAL_NOT_FOUND)
            return
        markup = kb.topic_actions(doc.id)
    elif scope not in (SCOPE_ALL, SCOPE_MINE):
        scope = SCOPE_ALL
    await db.set_scope(user_id, scope)
    await callback.message.edit_text(
        t.SCOPE_SET.format(scope=esc(await scope_name(db, user_id, scope))), reply_markup=markup,
    )


# --- курс и семестр -------------------------------------------------
async def ask_year(message: Message) -> None:
    await message.answer(t.ONBOARD_YEAR, reply_markup=kb.years())


@router.message(Command("semester"))
async def cmd_semester(message: Message, state: FSMContext) -> None:
    await state.clear()
    await ask_year(message)


@router.callback_query(kb.Profile.filter())
async def pick_profile(callback: CallbackQuery, callback_data: kb.Profile, db: Database) -> None:
    await callback.answer()
    if not callback.message:
        return
    if callback_data.step == "start":
        await callback.message.edit_text(t.ONBOARD_YEAR, reply_markup=kb.years())
    elif callback_data.step == "year" and 1 <= callback_data.value <= len(t.YEAR_LABELS):
        await callback.message.edit_text(t.ONBOARD_TERM, reply_markup=kb.terms(callback_data.value))
    elif callback_data.step == "term" and 1 <= callback_data.value <= 2 * len(t.YEAR_LABELS):
        await db.set_semester(callback.from_user.id, callback_data.value)
        await callback.message.edit_text(
            t.PROFILE_SAVED.format(label=semester_label(callback_data.value), shelf=t.BTN_SHELF)
        )
