"""Загрузка настроек из .env / переменных окружения."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "да"}


def _float(value: str | None, default: float) -> float:
    try:
        return max(1.0, float(value)) if value and value.strip() else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    bot_token: str
    gigachat_api_key: str
    gigachat_scope: str
    gigachat_model: str
    gigachat_verify_ssl: bool
    db_path: Path
    log_level: str
    library_uni_lectures: bool      # подключать скачанные лекции вузов из eval/sources
    allow_general_answers: bool     # нет ответа в материалах → отвечать из общих знаний GigaChat
    own_materials_boost: float      # во сколько раз конспекты студента важнее встроенных курсов

    # Ограничения обработки
    max_file_mb: int = 20          # лимит Telegram Bot API на скачивание
    chunk_chars: int = 900         # размер фрагмента для поиска
    chunk_overlap: int = 150
    top_k: int = 5                 # сколько фрагментов отдаём в LLM
    quiz_size: int = 5             # вопросов в одной самопроверке

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gigachat_api_key)


def load_settings() -> Settings:
    db_path = Path(os.getenv("DB_PATH", "data/vas.db"))
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path
    return Settings(
        bot_token=os.getenv("BOT_TOKEN", "").strip(),
        gigachat_api_key=os.getenv("GIGACHAT_API_KEY", "").strip(),
        gigachat_scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS").strip(),
        gigachat_model=os.getenv("GIGACHAT_MODEL", "GigaChat").strip(),
        gigachat_verify_ssl=_bool(os.getenv("GIGACHAT_VERIFY_SSL"), False),
        db_path=db_path,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        library_uni_lectures=_bool(os.getenv("LIBRARY_UNI_LECTURES"), True),
        allow_general_answers=_bool(os.getenv("ALLOW_GENERAL_ANSWERS"), True),
        own_materials_boost=_float(os.getenv("OWN_MATERIALS_BOOST"), 2.0),
    )


settings = load_settings()
