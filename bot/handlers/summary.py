"""Сценарий «Краткий конспект»: выбор материала → иерархическая суммаризация."""
from __future__ import annotations

import logging

from aiogram import Bot, F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from aiogram.utils.chat_action import ChatActionSender

from bot import keyboards as kb
from bot import texts as t
from bot.db import Database
from bot.handlers.utils import esc, md_to_html, send_long
from bot.services.agents import SummaryAgent

router = Router(name="summary")
log = logging.getLogger(__name__)


async def choose_summary(message: Message, db: Database, user_id: int) -> None:
    docs = await db.available_documents(user_id)
    if not docs:
        await message.answer(
            t.NO_MATERIALS.format(shelf=t.BTN_SHELF, upload=t.BTN_UPLOAD), reply_markup=kb.main_menu()
        )
        return
    await message.answer(t.SUMMARY_CHOOSE, reply_markup=kb.documents(docs, "summary"))


@router.message(Command("summary"))
@router.message(F.text == t.BTN_SUMMARY)
async def start_summary(message: Message, state: FSMContext, db: Database) -> None:
    await state.clear()
    await choose_summary(message, db, message.from_user.id)


@router.callback_query(kb.DocAction.filter(F.action == "summary"))
async def make_summary(
    callback: CallbackQuery, callback_data: kb.DocAction, bot: Bot, db: Database,
    summary_agent: SummaryAgent,
) -> None:
    user_id = callback.from_user.id
    doc = await db.get_document(user_id, callback_data.doc_id)
    await callback.answer()
    if not doc or not callback.message:
        if callback.message:
            await callback.message.answer(t.MATERIAL_NOT_FOUND)
        return

    await callback.message.edit_text(t.SUMMARY_PROCESSING.format(name=esc(doc.filename)))
    chunks = await db.get_chunks(doc.user_id, doc.id)
    try:
        async with ChatActionSender.typing(bot=bot, chat_id=callback.message.chat.id):
            summary, mode = await summary_agent.summarize(chunks)
    except Exception:  # noqa: BLE001 — показываем пользователю понятную ошибку
        log.exception("Ошибка конспекта для %s", doc.filename)
        await callback.message.edit_text(t.SUMMARY_FAILED)
        return

    await db.add_history(user_id, "summary", doc.filename, summary, True, 0)
    log.info("user=%s конспект «%s» [%s], %d символов", user_id, doc.filename, mode, len(summary))
    await callback.message.delete()
    text = t.SUMMARY_TITLE.format(name=esc(doc.filename)) + md_to_html(summary)
    if mode == "extractive":
        text += "\n\n" + t.SUMMARY_EXTRACTIVE_NOTE
    await send_long(callback.message, text, reply_markup=kb.main_menu())
