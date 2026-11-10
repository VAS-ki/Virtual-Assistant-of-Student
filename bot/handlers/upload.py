"""Сценарий «Загрузить материалы»: файл → текст → фрагменты → SQLite."""
from __future__ import annotations

import asyncio
import io
import logging

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot import keyboards as kb
from bot import texts as t
from bot.config import settings
from bot.db import SCOPE_ALL, Database
from bot.handlers.utils import esc
from bot.services.parsers import SUPPORTED, ParseError, chunk_units, file_type, parse_file
from bot.states import QuizStates, UploadStates

router = Router(name="upload")
log = logging.getLogger(__name__)


@router.message(Command("upload"))
@router.message(F.text == t.BTN_UPLOAD)
async def start_upload(message: Message, state: FSMContext) -> None:
    await state.set_state(UploadStates.waiting_file)
    await message.answer(
        t.UPLOAD_PROMPT.format(mb=settings.max_file_mb, cancel=t.BTN_CANCEL),
        reply_markup=kb.cancel_menu(),
    )


# Документ принимаем в любом состоянии, кроме самопроверки
@router.message(F.document, ~StateFilter(QuizStates.answering))
async def handle_document(message: Message, bot: Bot, db: Database, state: FSMContext) -> None:
    doc = message.document
    name = doc.file_name or "файл"
    in_upload_mode = await state.get_state() == UploadStates.waiting_file
    reply_kb = kb.cancel_menu() if in_upload_mode else kb.main_menu()

    if file_type(name) not in SUPPORTED:
        await message.answer(t.UPLOAD_BAD_FORMAT, reply_markup=reply_kb)
        return
    if doc.file_size and doc.file_size > settings.max_file_mb * 1024 * 1024:
        await message.answer(t.UPLOAD_TOO_BIG.format(mb=settings.max_file_mb), reply_markup=reply_kb)
        return

    user_id = message.from_user.id
    existing = await db.list_documents(user_id)
    if any(d.filename == name for d in existing):
        await message.answer(
            t.UPLOAD_DUPLICATE.format(name=esc(name), materials=t.BTN_MATERIALS), reply_markup=reply_kb
        )
        return

    status = await message.answer(t.UPLOAD_PROCESSING.format(name=esc(name)))
    try:
        buffer = io.BytesIO()
        await bot.download(doc, destination=buffer)
    except TelegramBadRequest as exc:
        log.warning("Не удалось скачать файл %s: %s", name, exc)
        await status.edit_text(t.UPLOAD_DOWNLOAD_ERROR)
        return

    try:
        # Разбор файла — CPU-задача, уносим из event loop
        units = await asyncio.to_thread(parse_file, name, buffer.getvalue())
        chunks = await asyncio.to_thread(
            chunk_units, units, settings.chunk_chars, settings.chunk_overlap
        )
    except ParseError as exc:
        log.info("Файл %s не разобран: %s", name, exc)
        await status.edit_text(t.UPLOAD_PARSE_ERROR.format(reason=esc(str(exc))))
        return

    await db.add_document(user_id, name, file_type(name), len(units), chunks)
    if (await db.get_scope(user_id)).startswith("doc:"):
        await db.set_scope(user_id, SCOPE_ALL)      # иначе новый файл не попадёт в поиск
    log.info("Пользователь %s загрузил %s: %d частей, %d фрагментов", user_id, name, len(units), len(chunks))
    await status.delete()
    await message.answer(
        t.UPLOAD_OK.format(name=esc(name), units=len(units), chunks=len(chunks)),
        reply_markup=reply_kb,
    )


@router.message(UploadStates.waiting_file, ~F.text.in_(t.MENU_BUTTONS), ~F.text.startswith("/"))
async def upload_wrong_content(message: Message) -> None:
    await message.answer(t.UPLOAD_WAIT_FILE.format(cancel=t.BTN_CANCEL), reply_markup=kb.cancel_menu())
