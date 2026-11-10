"""Маршрутизатор: определяет намерение студента по свободному тексту."""
from __future__ import annotations

import re
from enum import Enum


class Intent(str, Enum):
    QA = "qa"
    SUMMARY = "summary"
    QUIZ = "quiz"
    WEAK = "weak"
    SMALLTALK = "smalltalk"


_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (Intent.WEAK, re.compile(r"слаб\w* тем|хвост|что (мне )?повтор|что подтянуть", re.I)),
    (Intent.QUIZ, re.compile(
        r"самопровер|проверь меня|завали|погоняй|потренир|тест\b|тестир|вопрос\w* для (само)?проверки|"
        r"проверочн|экзамен\w* вопрос|погоняй", re.I)),
    (Intent.SUMMARY, re.compile(
        r"конспект|шпор|кратк\w* (содерж|пересказ|изложен)|перескаж|суммари|выжимк|"
        r"основн\w* (мысл|иде|тезис)|тезис", re.I)),
    (Intent.SMALLTALK, re.compile(
        r"^(привет|здравствуй\w*|добр\w* (день|утро|вечер)|спасибо|благодарю|ок|хорошо|пока)[!. ]*$",
        re.I)),
]


def detect_intent(text: str) -> Intent:
    text = text.strip()
    for intent, pattern in _PATTERNS:
        if pattern.search(text):
            return intent
    return Intent.QA
