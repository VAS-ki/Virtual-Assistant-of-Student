"""Мидлвари: регистрация пользователя и защита от флуда."""
from __future__ import annotations

import logging
import time
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

from bot.db import Database

log = logging.getLogger(__name__)


class UserMiddleware(BaseMiddleware):
    """Сохраняет/обновляет пользователя в БД (для профиля и метрик удержания)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def __call__(
        self, handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject, data: dict[str, Any],
    ) -> Any:
        user = getattr(event, "from_user", None)
        if user is None:
            return None          # сообщения от каналов и т.п. игнорируем
        await self.db.touch_user(user.id, user.username, user.full_name)
        return await handler(event, data)


class ThrottleMiddleware(BaseMiddleware):
    """Не чаще одного сообщения в `rate` секунд от одного пользователя."""

    def __init__(self, rate: float = 0.7) -> None:
        self.rate = rate
        self._last: dict[int, float] = {}

    async def __call__(
        self, handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject, data: dict[str, Any],
    ) -> Any:
        user = getattr(event, "from_user", None)
        # документы не ограничиваем: их часто шлют пачкой
        if isinstance(event, Message) and user and not event.document:
            now = time.monotonic()
            if now - self._last.get(user.id, 0.0) < self.rate:
                log.debug("Флуд от %s — сообщение пропущено", user.id)
                return None
            self._last[user.id] = now
        return await handler(event, data)
