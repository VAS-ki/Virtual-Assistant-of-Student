"""Общие помощники для обработчиков."""
from __future__ import annotations

import html
import re

from aiogram.types import InlineKeyboardMarkup, Message, ReplyKeyboardMarkup

TG_LIMIT = 4000


def esc(text: str) -> str:
    return html.escape(text, quote=False)


_CODE_BLOCK = re.compile(r"```[\w+-]*\n?(.*?)```", re.S)
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_HEADING = re.compile(r"^#{1,6}\s+(.+)$", re.M)


def md_to_html(text: str) -> str:
    """Markdown из ответа LLM → HTML Telegram: код, жирный, заголовки. Остальное экранируется."""
    blocks: list[str] = []

    def keep_block(m: re.Match) -> str:
        blocks.append(f"<pre>{esc(m.group(1).rstrip())}</pre>")
        return f"\x00{len(blocks) - 1}\x00"

    text = _CODE_BLOCK.sub(keep_block, text)
    text = esc(text)
    text = _INLINE_CODE.sub(r"<code>\1</code>", text)
    text = _BOLD.sub(r"<b>\1</b>", text)
    text = _HEADING.sub(r"<b>\1</b>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: blocks[int(m.group(1))], text)


def split_text(text: str, limit: int = TG_LIMIT) -> list[str]:
    """Режет длинный текст по абзацам/строкам, чтобы уложиться в лимит Telegram."""
    parts: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


async def send_long(
    message: Message, text: str,
    reply_markup: InlineKeyboardMarkup | ReplyKeyboardMarkup | None = None,
) -> Message:
    """Отправляет длинный HTML-текст несколькими сообщениями; клавиатура — у последнего."""
    chunks = split_text(text)
    # Если длинный блок кода разрезан между сообщениями, закрываем и снова открываем <pre>
    for i in range(len(chunks) - 1):
        if chunks[i].count("<pre>") > chunks[i].count("</pre>"):
            chunks[i] += "</pre>"
            chunks[i + 1] = "<pre>" + chunks[i + 1]
    sent = message
    for i, chunk in enumerate(chunks):
        markup = reply_markup if i == len(chunks) - 1 else None
        sent = await message.answer(chunk, reply_markup=markup)
    return sent
