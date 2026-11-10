"""«Мои материалы» (список/удаление) и «Слабые темы»."""
from __future__ import annotations

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message

from bot import keyboards as kb
from bot import texts as t
from bot.db import Database
from bot.handlers.utils import esc, send_long

router = Router(name="materials")


@router.message(Command("materials"))
@router.message(F.text == t.BTN_MATERIALS)
async def list_materials(message: Message, state: FSMContext, db: Database) -> None:
    await state.clear()
    docs = await db.list_documents(message.from_user.id)
    if not docs:
        await message.answer(
            t.MATERIALS_EMPTY.format(upload=t.BTN_UPLOAD, shelf=t.BTN_SHELF), reply_markup=kb.main_menu()
        )
        return
    lines = [
        t.MATERIALS_ITEM.format(i=i, name=esc(d.filename), units=d.units, chunks=d.chunks)
        for i, d in enumerate(docs, start=1)
    ]
    text = t.MATERIALS_TITLE.format(n=len(docs)) + "\n".join(lines) + "\n" + t.MATERIALS_HINT
    await send_long(message, text, reply_markup=kb.documents(docs, "delete"))


@router.callback_query(kb.DocAction.filter(F.action == "delete"))
async def delete_material(callback: CallbackQuery, callback_data: kb.DocAction, db: Database) -> None:
    user_id = callback.from_user.id
    doc = await db.get_document(user_id, callback_data.doc_id)
    if not doc or not await db.delete_document(user_id, doc.id):
        await callback.answer(t.MATERIAL_NOT_FOUND, show_alert=True)
        return
    await callback.answer()
    if callback.message:
        docs = await db.list_documents(user_id)
        text = t.MATERIAL_DELETED.format(name=esc(doc.filename))
        await callback.message.edit_text(
            text, reply_markup=kb.documents(docs, "delete") if docs else None
        )


async def show_weak(message: Message, db: Database, user_id: int) -> None:
    topics = await db.weak_topics(user_id)
    if not topics:
        await message.answer(t.WEAK_EMPTY.format(quiz=t.BTN_QUIZ), reply_markup=kb.main_menu())
        return
    lines = [t.WEAK_ITEM.format(topic=esc(tp), pct=round(s * 100), n=n) for tp, s, n in topics]
    await message.answer(t.WEAK_TITLE + "\n".join(lines), reply_markup=kb.main_menu())


@router.message(Command("weak"))
@router.message(F.text == t.BTN_WEAK)
async def weak_topics(message: Message, state: FSMContext, db: Database) -> None:
    await state.clear()
    await show_weak(message, db, message.from_user.id)
