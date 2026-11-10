"""Цветное логирование в консоль."""
from __future__ import annotations

import logging
import sys

_COLORS = {
    logging.DEBUG: "\033[36m",     # голубой
    logging.INFO: "\033[32m",      # зелёный
    logging.WARNING: "\033[33m",   # жёлтый
    logging.ERROR: "\033[31m",     # красный
    logging.CRITICAL: "\033[1;41m",
}
_RESET = "\033[0m"
_DIM = "\033[2m"


class ColorFormatter(logging.Formatter):
    def __init__(self, use_color: bool) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        time = self.formatTime(record, self.datefmt)
        level = f"{record.levelname:<8}"
        name = record.name
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        if not self.use_color:
            return f"{time} | {level} | {name} | {message}"
        color = _COLORS.get(record.levelno, "")
        return f"{_DIM}{time}{_RESET} | {color}{level}{_RESET} | {_DIM}{name}{_RESET} | {message}"


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColorFormatter(use_color=sys.stdout.isatty()))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # Приглушаем шумные библиотеки
    logging.getLogger("aiogram.event").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
