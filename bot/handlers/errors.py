"""Глобальный обработчик ошибок: логируем и отвечаем пользователю, бот не падает."""
from __future__ import annotations

import logging

from aiogram import Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import ErrorEvent

from bot import keyboards as kb
from bot import texts as t

router = Router(name="errors")
log = logging.getLogger(__name__)


@router.errors()
async def on_error(event: ErrorEvent) -> bool:
    log.exception("Необработанная ошибка: %s", event.exception, exc_info=event.exception)
    update = event.update
    try:
        if update.message:
            await update.message.answer(t.ERROR, reply_markup=kb.main_menu())
        elif update.callback_query:
            await update.callback_query.answer(t.ERROR[:190], show_alert=True)
    except TelegramAPIError:
        log.warning("Не удалось сообщить пользователю об ошибке")
    return True
