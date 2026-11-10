"""/start, /help, /cancel, /stats и главное меню."""
from __future__ import annotations

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from bot import keyboards as kb
from bot import texts as t
from bot.config import settings
from bot.db import Database
from bot.handlers.shelf import ask_year
from bot.handlers.utils import esc

router = Router(name="common")


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext, db: Database) -> None:
    await state.clear()
    name = esc(message.from_user.first_name if message.from_user else "студент")
    semester = await db.get_semester(message.from_user.id)
    shelf = len(await db.list_library(semester))
    await message.answer(
        t.START.format(name=name, shelf=shelf, shelf_btn=t.BTN_SHELF, upload=t.BTN_UPLOAD),
        reply_markup=kb.main_menu(),
    )
    if semester is None:
        await ask_year(message)        # первый запуск: запоминаем курс и семестр


@router.message(Command("help"))
@router.message(F.text == t.BTN_HELP)
async def cmd_help(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(
        t.HELP.format(
            shelf=t.BTN_SHELF, upload=t.BTN_UPLOAD, ask=t.BTN_ASK, summary=t.BTN_SUMMARY,
            quiz=t.BTN_QUIZ, weak=t.BTN_WEAK, materials=t.BTN_MATERIALS,
            mb=settings.max_file_mb, n=settings.quiz_size,
        ),
        reply_markup=kb.main_menu(),
    )


@router.message(Command("menu"))
async def cmd_menu(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(t.MENU, reply_markup=kb.main_menu())


@router.message(Command("cancel"))
@router.message(F.text == t.BTN_CANCEL)
async def cmd_cancel(message: Message, state: FSMContext) -> None:
    current = await state.get_state()
    await state.clear()
    await message.answer(t.CANCELLED if current else t.NOTHING_TO_CANCEL, reply_markup=kb.main_menu())


@router.message(Command("stats"))
async def cmd_stats(message: Message, db: Database) -> None:
    s = await db.stats()
    per_user = s["requests_week"] / s["active_week"] if s["active_week"] else 0.0
    await message.answer(
        t.STATS.format(
            **s, per_user=per_user, grounded=s["grounded_share"] * 100,
            p95=s["p95_latency_ms"] / 1000, retention=s["retention_week"] * 100,
        )
    )
