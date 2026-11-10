"""Свободный текст вне сценариев → маршрутизатор намерений."""
from __future__ import annotations

from aiogram import Bot, F, Router
from aiogram.filters import StateFilter
from aiogram.types import Message

from bot import keyboards as kb
from bot import texts as t
from bot.db import Database
from bot.handlers.materials import show_weak
from bot.handlers.qa import answer_question
from bot.handlers.quiz import choose_quiz
from bot.handlers.summary import choose_summary
from bot.services.agents import GeneralAgent, QAAgent
from bot.services.router import Intent, detect_intent

router = Router(name="fallback")


@router.message(StateFilter(None), F.text, ~F.text.startswith("/"))
async def free_text(
    message: Message, bot: Bot, db: Database, qa_agent: QAAgent, general_agent: GeneralAgent,
) -> None:
    intent = detect_intent(message.text)
    user_id = message.from_user.id
    if intent is Intent.SMALLTALK:
        await message.answer(t.SMALLTALK, reply_markup=kb.main_menu())
    elif intent is Intent.SUMMARY:
        await choose_summary(message, db, user_id)
    elif intent is Intent.QUIZ:
        await choose_quiz(message, db, user_id)
    elif intent is Intent.WEAK:
        await show_weak(message, db, user_id)
    else:
        await answer_question(message, bot, db, qa_agent, general_agent, message.text.strip())


@router.message()
async def unknown(message: Message) -> None:
    await message.answer(t.UNKNOWN_CONTENT, reply_markup=kb.main_menu())
