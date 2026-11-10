"""Клиент GigaChat API (OAuth + chat/completions) с кэшем токена и повторами."""
from __future__ import annotations

import asyncio
import logging
import time
import uuid

import httpx

log = logging.getLogger(__name__)

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"


class LLMError(Exception):
    """LLM недоступна или вернула ошибку."""


class GigaChatClient:
    def __init__(self, auth_key: str, scope: str, model: str, verify_ssl: bool) -> None:
        self.auth_key = auth_key
        self.scope = scope
        self.model = model
        self._client = httpx.AsyncClient(verify=verify_ssl, timeout=httpx.Timeout(60.0, connect=10.0))
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.auth_key)

    async def close(self) -> None:
        await self._client.aclose()

    async def _get_token(self, force: bool = False) -> str:
        async with self._lock:
            if not force and self._token and time.time() < self._expires_at - 60:
                return self._token
            try:
                resp = await self._client.post(
                    OAUTH_URL,
                    headers={
                        "Content-Type": "application/x-www-form-urlencoded",
                        "Accept": "application/json",
                        "RqUID": str(uuid.uuid4()),
                        "Authorization": f"Basic {self.auth_key}",
                    },
                    data={"scope": self.scope},
                )
            except httpx.HTTPError as exc:
                raise LLMError(f"нет соединения с сервером авторизации GigaChat: {exc}") from exc
            if resp.status_code != 200:
                raise LLMError(f"авторизация GigaChat не удалась: {resp.status_code} {resp.text[:200]}")
            payload = resp.json()
            self._token = payload["access_token"]
            # expires_at приходит в миллисекундах
            self._expires_at = float(payload.get("expires_at", 0)) / 1000 or time.time() + 1500
            log.info("Получен токен GigaChat")
            return self._token

    async def chat(
        self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int = 1024,
    ) -> str:
        if not self.enabled:
            raise LLMError("ключ GigaChat не задан")
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        last_error: Exception | None = None
        for attempt in range(3):
            token = await self._get_token(force=attempt > 0 and isinstance(last_error, PermissionError))
            try:
                resp = await self._client.post(
                    CHAT_URL,
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                    json=body,
                )
            except httpx.HTTPError as exc:
                last_error = exc
                log.warning("GigaChat: сетевая ошибка (попытка %d): %s", attempt + 1, exc)
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 401:
                last_error = PermissionError("token expired")
                continue
            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = LLMError(f"HTTP {resp.status_code}")
                log.warning("GigaChat: HTTP %d (попытка %d)", resp.status_code, attempt + 1)
                await asyncio.sleep(2 * (attempt + 1))
                continue
            if resp.status_code != 200:
                raise LLMError(f"GigaChat вернул {resp.status_code}: {resp.text[:200]}")
            try:
                return resp.json()["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError, ValueError) as exc:
                raise LLMError("неожиданный формат ответа GigaChat") from exc
        raise LLMError(f"GigaChat недоступен: {last_error}")
