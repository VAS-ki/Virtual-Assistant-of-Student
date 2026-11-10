"""Сценарий «Вопросы для самопроверки»: генерация → ответы → проверка → слабые темы."""
from __future__ import annotations

import logging
import math

from aiogram import Bot, F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from aiogram.utils.chat_action import ChatActionSender

from bot import keyboards as kb
from bot import texts as t
from bot.config import settings
from bot.db import SCOPE_ALL, Database
from bot.handlers.utils import esc
from bot.services.agents import ExamAgent, QuizQuestion
from bot.states import QuizStates

router = Router(name="quiz")
log = logging.getLogger(__name__)


async def choose_quiz(message: Message, db: Database, user_id: int) -> None:
    docs = await db.available_documents(user_id)
    if not docs:
        await message.answer(
            t.NO_MATERIALS.format(shelf=t.BTN_SHELF, upload=t.BTN_UPLOAD), reply_markup=kb.main_menu()
        )
        return
    await message.answer(t.QUIZ_CHOOSE, reply_markup=kb.documents(docs, "quiz", with_all=True))


@router.message(Command("quiz"))
@router.message(F.text == t.BTN_QUIZ)
async def start_quiz(message: Message, state: FSMContext, db: Database) -> None:
    await state.clear()
    await choose_quiz(message, db, message.from_user.id)


def stars(difficulty: float) -> str:
    """Сложность (семестр + продвинутость темы): 1–2 семестр → ●○○○○, 3–4 → ●●○○○ … 9+ → ●●●●●."""
    level = max(1, min(5, math.ceil(difficulty / 2)))
    return "●" * level + "○" * (5 - level)


async def _ask_current(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    q = data["questions"][data["idx"]]
    await message.answer(
        t.QUIZ_QUESTION.format(
            i=data["idx"] + 1, n=len(data["questions"]), stars=stars(q.get("difficulty", 1.0)),
            question=esc(q["question"]), topic=esc(q["topic"]),
        ),
        reply_markup=kb.quiz_menu(),
    )


async def _finish(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    await state.clear()
    asked = data.get("idx", 0)
    score = data.get("score", 0.0)
    n = max(asked, 1)
    pct = round(score / n * 100)
    advice = t.QUIZ_ADVICE_GOOD if pct >= 70 else t.QUIZ_ADVICE_BAD.format(weak=t.BTN_WEAK)
    await message.answer(
        t.QUIZ_RESULT.format(score=score, n=asked, pct=pct, advice=advice),
        reply_markup=kb.main_menu(),
    )


@router.callback_query(kb.DocAction.filter(F.action == "quiz"))
async def make_quiz(
    callback: CallbackQuery, callback_data: kb.DocAction, bot: Bot, db: Database,
    state: FSMContext, exam_agent: ExamAgent,
) -> None:
    user_id = callback.from_user.id
    await callback.answer()
    if not callback.message:
        return
    if callback_data.doc_id:
        doc = await db.get_document(user_id, callback_data.doc_id)
        if not doc:
            await callback.message.answer(t.MATERIAL_NOT_FOUND)
            return
        chunks = await db.get_chunks(doc.user_id, doc.id)
    else:
        chunks = await db.chunks_for_scope(user_id, SCOPE_ALL)   # уже без старших семестров

    await callback.message.edit_text(t.QUIZ_PREPARING)
    async with ChatActionSender.typing(bot=bot, chat_id=callback.message.chat.id):
        questions = await exam_agent.generate(chunks, settings.quiz_size)
    if not questions:
        await callback.message.edit_text(t.QUIZ_FAILED)
        return

    log.info("user=%s самопроверка: %d вопросов", user_id, len(questions))
    await callback.message.delete()
    await state.set_state(QuizStates.answering)
    await state.set_data({"questions": [q.to_dict() for q in questions], "idx": 0, "score": 0.0})
    if len(questions) > 1:
        await callback.message.answer(t.QUIZ_ORDER_NOTE)
    await _ask_current(callback.message, state)


@router.message(QuizStates.answering, F.text == t.BTN_FINISH_QUIZ)
async def quiz_finish(message: Message, state: FSMContext) -> None:
    await _finish(message, state)


@router.message(QuizStates.answering, F.text == t.BTN_SKIP)
async def quiz_skip(message: Message, state: FSMContext, db: Database) -> None:
    data = await state.get_data()
    q = data["questions"][data["idx"]]
    await db.add_quiz_result(message.from_user.id, q["doc_id"], q["topic"], q["question"], "", 0.0)
    await message.answer(t.QUIZ_SKIPPED + "\n" + t.QUIZ_REFERENCE.format(answer=esc(q["answer"])))
    await _next(message, state, data, 0.0)


async def _next(message: Message, state: FSMContext, data: dict, gained: float) -> None:
    data["idx"] += 1
    data["score"] += gained
    await state.set_data(data)
    if data["idx"] >= len(data["questions"]):
        await _finish(message, state)
    else:
        await _ask_current(message, state)


@router.message(QuizStates.answering, F.text, ~F.text.in_(t.MENU_BUTTONS), ~F.text.startswith("/"))
async def quiz_answer(
    message: Message, bot: Bot, state: FSMContext, db: Database, exam_agent: ExamAgent,
) -> None:
    data = await state.get_data()
    q = QuizQuestion(**data["questions"][data["idx"]])
    async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):
        score, comment = await exam_agent.check(q, message.text.strip())
    await db.add_quiz_result(message.from_user.id, q.doc_id, q.topic, q.question, message.text, score)

    verdict = t.QUIZ_RIGHT if score >= 0.8 else t.QUIZ_PARTIAL if score >= 0.4 else t.QUIZ_WRONG
    reply = [verdict]
    if comment:
        reply.append(esc(comment))
    if score < 0.8:
        reply.append(t.QUIZ_REFERENCE.format(answer=esc(q.answer)))
    await message.answer("\n".join(reply))
    await _next(message, state, data, score)


@router.message(QuizStates.answering, ~F.text)
async def quiz_not_text(message: Message) -> None:
    await message.answer(t.QUIZ_TEXT_ONLY.format(skip=t.BTN_SKIP))
