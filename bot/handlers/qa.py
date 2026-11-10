"""Сценарий «Задать вопрос»: агент вопросов и ответов + оценка полезности."""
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
from bot.handlers.shelf import scope_name
from bot.handlers.utils import esc, md_to_html, send_long
from bot.services.agents import GeneralAgent, QAAgent
from bot.states import AskStates

router = Router(name="qa")
log = logging.getLogger(__name__)


@router.message(Command("ask"))
@router.message(F.text == t.BTN_ASK)
async def start_ask(message: Message, state: FSMContext, db: Database) -> None:
    user_id = message.from_user.id
    if not await db.available_documents(user_id):
        await state.clear()
        await message.answer(
            t.NO_MATERIALS.format(shelf=t.BTN_SHELF, upload=t.BTN_UPLOAD), reply_markup=kb.main_menu()
        )
        return
    await state.set_state(AskStates.waiting_question)
    scope = await scope_name(db, user_id, await db.get_scope(user_id))
    await message.answer(
        t.ASK_PROMPT.format(scope=esc(scope), shelf=t.BTN_SHELF, cancel=t.BTN_CANCEL),
        reply_markup=kb.cancel_menu(),
    )


async def answer_question(
    message: Message, bot: Bot, db: Database, qa_agent: QAAgent, general_agent: GeneralAgent,
    question: str, reply_markup=None,
) -> None:
    """Общая точка входа: используется и в режиме вопросов, и маршрутизатором."""
    user_id = message.from_user.id
    reply_markup = reply_markup or kb.main_menu()
    chunks = await db.chunks_for_scope(user_id, await db.get_scope(user_id))
    if not chunks:
        await message.answer(
            t.NO_MATERIALS.format(shelf=t.BTN_SHELF, upload=t.BTN_UPLOAD), reply_markup=kb.main_menu()
        )
        return

    status = await message.answer(t.ASK_THINKING)
    async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):
        dialog = await db.recent_dialog(user_id)
        result = await qa_agent.answer(question, chunks, dialog)

    if not result.found and general_agent.enabled:
        await answer_general(message, bot, db, general_agent, question, dialog, status, reply_markup)
        return

    await status.delete()
    if not result.found:
        await db.add_history(user_id, "qa", question, t.ASK_NOT_FOUND, True, result.latency_ms)
        not_found = t.ASK_NOT_FOUND.format(shelf=t.BTN_SHELF)
        await message.answer(not_found, reply_markup=reply_markup)
        log.info("user=%s вопрос без ответа в материалах (%d мс)", user_id, result.latency_ms)
        return

    parts = [md_to_html(result.text)]
    parts.append(t.ASK_SOURCES.format(sources="\n".join(esc(s) for s in result.sources)))
    if not result.grounded:
        parts.append(t.ASK_LOW_GROUNDING)
    if result.mode == "extractive":
        parts.append(t.ASK_EXTRACTIVE_NOTE)
    history_id = await db.add_history(
        user_id, "qa", question, result.text, result.grounded, result.latency_ms
    )
    log.info(
        "user=%s ответ [%s] за %d мс, источников: %d", user_id, result.mode,
        result.latency_ms, len(result.sources),
    )
    await send_long(message, "\n\n".join(parts), reply_markup=reply_markup)
    await message.answer(t.RATE_PROMPT, reply_markup=kb.rating(history_id))


async def answer_general(
    message: Message, bot: Bot, db: Database, general_agent: GeneralAgent, question: str,
    dialog: list[tuple[str, str]], status: Message, reply_markup,
) -> None:
    """В материалах ответа нет → учебный вопрос уходит GigaChat с явной пометкой."""
    user_id = message.from_user.id
    await status.edit_text(t.ASK_GENERAL_THINKING)
    async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):
        result = await general_agent.answer(question, dialog)
    await status.delete()
    if not result.found:
        await db.add_history(user_id, "general", question, t.ASK_NOT_FOUND, False, result.latency_ms)
        await message.answer(t.ASK_NOT_FOUND.format(shelf=t.BTN_SHELF), reply_markup=reply_markup)
        log.info("user=%s вопрос не по учёбе или GigaChat недоступен", user_id)
        return
    history_id = await db.add_history(
        user_id, "general", question, result.text, False, result.latency_ms
    )
    log.info("user=%s ответ из общих знаний GigaChat за %d мс", user_id, result.latency_ms)
    await send_long(message, t.ASK_GENERAL_NOTE + "\n\n" + md_to_html(result.text), reply_markup=reply_markup)
    await message.answer(t.RATE_PROMPT, reply_markup=kb.rating(history_id))


@router.message(AskStates.waiting_question, F.text, ~F.text.in_(t.MENU_BUTTONS), ~F.text.startswith("/"))
async def ask_question(
    message: Message, bot: Bot, db: Database, qa_agent: QAAgent, general_agent: GeneralAgent,
) -> None:
    await answer_question(
        message, bot, db, qa_agent, general_agent, message.text.strip(), kb.cancel_menu()
    )


@router.message(AskStates.waiting_question, ~F.text)
async def ask_not_text(message: Message) -> None:
    await message.answer(t.ASK_TEXT_ONLY)


@router.callback_query(kb.Rate.filter())
async def rate_answer(callback: CallbackQuery, callback_data: kb.Rate, db: Database) -> None:
    value = max(1, min(5, callback_data.value))
    await db.set_rating(callback.from_user.id, callback_data.history_id, value)
    thanks = t.RATE_THANKS.format(rating=value)
    await callback.answer(thanks)
    if callback.message:
        await callback.message.edit_text(thanks)
