"""Точка входа: python main.py"""
from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramUnauthorizedError
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import BotCommand

from bot.config import settings
from bot.db import Database
from bot.handlers import setup_routers
from bot.logging_setup import setup_logging
from bot.middlewares import ThrottleMiddleware, UserMiddleware
from bot.services import library
from bot.services.agents import ExamAgent, GeneralAgent, QAAgent, SummaryAgent
from bot.services.llm import GigaChatClient

log = logging.getLogger("vas")

COMMANDS = [
    BotCommand(command="start", description="Главное меню"),
    BotCommand(command="courses", description="Курсы"),
    BotCommand(command="semester", description="Курс и семестр"),
    BotCommand(command="ask", description="Задать вопрос"),
    BotCommand(command="upload", description="Загрузить материалы"),
    BotCommand(command="summary", description="Краткий конспект"),
    BotCommand(command="quiz", description="Вопросы для самопроверки"),
    BotCommand(command="materials", description="Мои материалы"),
    BotCommand(command="weak", description="Слабые темы"),
    BotCommand(command="stats", description="Статистика"),
    BotCommand(command="help", description="Помощь"),
    BotCommand(command="cancel", description="Отменить действие"),
]


async def main() -> None:
    setup_logging(settings.log_level)
    if not settings.bot_token:
        log.critical("BOT_TOKEN не задан. Впишите токен бота в файл .env")
        sys.exit(1)
    if not settings.llm_enabled:
        log.warning("GIGACHAT_API_KEY не задан — бот работает в экстрактивном режиме без LLM")

    db = Database(settings.db_path)
    await db.connect()
    shelf = await library.sync(db)
    log.info("Полка курсов: %d", shelf)
    llm = GigaChatClient(
        settings.gigachat_api_key, settings.gigachat_scope,
        settings.gigachat_model, settings.gigachat_verify_ssl,
    )

    bot = Bot(settings.bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(storage=MemoryStorage())
    # Зависимости, доступные в обработчиках по имени аргумента
    dp["db"] = db
    dp["qa_agent"] = QAAgent(llm, top_k=settings.top_k)
    dp["summary_agent"] = SummaryAgent(llm)
    dp["exam_agent"] = ExamAgent(llm)
    dp["general_agent"] = GeneralAgent(llm, enabled=settings.allow_general_answers)

    dp.message.outer_middleware(ThrottleMiddleware())
    dp.message.middleware(UserMiddleware(db))
    dp.callback_query.middleware(UserMiddleware(db))
    dp.include_router(setup_routers())

    try:
        me = await bot.get_me()
        await bot.set_my_commands(COMMANDS)
        log.info("ВАСь запущен: @%s | LLM: %s", me.username,
                 settings.gigachat_model if settings.llm_enabled else "выключена")
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    except TelegramUnauthorizedError:
        log.critical("Telegram отклонил BOT_TOKEN — проверьте токен в .env")
    finally:
        await llm.close()
        await db.close()
        await bot.session.close()
        log.info("Бот остановлен")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
