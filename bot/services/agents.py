"""Агенты ВАСи: вопросы-ответы (RAG + верификатор), конспекты, самопроверка.

Каждый агент работает в двух режимах:
* с LLM (GigaChat) — если задан GIGACHAT_API_KEY;
* без LLM (экстрактивный режим) — ответы собираются из найденных фрагментов,
  чтобы бот оставался рабочим и проверяемым даже без ключа.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field

from bot.db import Chunk
from bot.services import retriever
from bot.services.llm import GigaChatClient, LLMError

log = logging.getLogger(__name__)

NO_DATA = "НЕТ_ДАННЫХ"
MIN_SUPPORT = 0.45           # ниже — считаем, что в материалах нет ответа (подобрано по eval)
MIN_SUPPORT_LLM = 0.2        # с LLM: пограничные вопросы решает модель
MIN_GROUNDING = 0.45         # доля слов ответа, найденных во фрагментах: ниже — предупреждение
REJECT_GROUNDING = 0.35      # ниже — ответ взят не из фрагментов (общие знания модели)

_DEFINITION_QUESTION = re.compile(
    r"^\s*(что так\w*|что называ\w*|как\w* \w+ называ\w*|what (is|are)|define)\b", re.I
)
_DEFINITION_SENTENCE = re.compile(
    r"называ\w*|\s[—–-]\s+это\b|^[^—–.]{2,80}\s[—–]\s|определяется как|"
    r"is called|are called|is defined|we say|definition",
    re.I,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")
_CYR = re.compile(r"[а-яА-ЯёЁ]")
_LAT = re.compile(r"[a-zA-Z]")


def language(text: str) -> str:
    return "ru" if len(_CYR.findall(text)) >= len(_LAT.findall(text)) else "en"


def corpus_languages(chunks: list[Chunk]) -> set[str]:
    step = max(1, len(chunks) // 50)                 # хватает выборки из ~50 фрагментов
    return {language(c.text) for c in chunks[::step]}


# Точки, на которых предложение не кончается: «англ.», «т. е.», «рис.», инициалы «Г. М.»
_ABBREVIATIONS = re.compile(
    r"\b(англ|лат|греч|франц|нем|см|рис|табл|гл|стр|др|пр|т\.\s?е|т\.\s?к|т\.\s?д|т\.\s?п|"
    r"e\.g|i\.e|fig|eq|vs|etc|al|resp|cf|Dr|Mr|Prof)\.(?=\s)",
    re.I,
)
_INITIAL = re.compile(r"(?<![\w.])([А-ЯЁA-Z])\.(?=\s+[А-ЯЁA-Z])")
_DOT = "\u2024"   # временная замена точки


def sentences(text: str) -> list[str]:
    """Предложения текста без заголовков (коротких строк без знака конца предложения)."""
    text = _ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", _DOT), text)
    text = _INITIAL.sub(lambda m: m.group(1) + _DOT, text)
    out = []
    for s in _SENT_SPLIT.split(text):
        s = s.replace(_DOT, ".")
        s = s.strip()
        if len(s) <= 20 or (len(s) < 80 and not s.endswith((".", "!", "?", "…", ":", ";"))):
            continue
        out.append(s)
    return out


# =====================================================================
# Агент вопросов и ответов: поиск → реранкер → ответ → верификатор
# =====================================================================
@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    grounded: bool = True
    found: bool = True
    latency_ms: int = 0
    mode: str = "llm"


TRANSLATE = (
    "Переведи вопрос студента на {lang} язык для поиска по учебным материалам. "
    "Сохрани термины предмета. Верни только перевод, без пояснений."
)
LANG_NAMES = {"ru": "русский", "en": "английский"}

QA_SYSTEM = (
    "Ты — ВАСь, виртуальный ассистент студента. Отвечай ТОЛЬКО на основе фрагментов "
    "учебных материалов, которые даны ниже, и ничего не добавляй из общих знаний.\n"
    "Формат ответа: сначала прямой ответ одним предложением, затем 2–4 коротких пункта пояснения. "
    "Используй формулировки и определения из фрагментов. Пиши по-русски, даже если фрагменты на "
    "английском; термины из английских фрагментов давай с английским названием в скобках, "
    "например «хеш-таблица (hash table)».\n"
    "После каждого утверждения ставь номер фрагмента в квадратных скобках, например [2].\n"
    f"Если во фрагментах нет ответа на вопрос или термин только упоминается без объяснения, "
    f"ответь ровно одним словом: {NO_DATA}.\n"
    "Фрагменты с пометкой «конспект студента» важнее остальных: опирайся в первую очередь на них."
)


class QAAgent:
    def __init__(self, llm: GigaChatClient, top_k: int = 5) -> None:
        self.llm = llm
        self.top_k = top_k

    async def answer(
        self, question: str, chunks: list[Chunk], dialog: list[tuple[str, str]] | None = None,
    ) -> Answer:
        started = time.perf_counter()
        result = await self._answer(question, chunks, dialog or [])
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    async def _answer(
        self, question: str, chunks: list[Chunk], dialog: list[tuple[str, str]],
    ) -> Answer:
        hits, support = retriever.retrieve(chunks, question, self.top_k)
        # Вопрос на одном языке, а часть материалов на другом (русский вопрос к лекции MIT):
        # поиск по словам их не свяжет, поэтому с LLM переводим вопрос и ищем ещё раз
        if self.llm.enabled and support < MIN_SUPPORT:
            other = corpus_languages(chunks) - {language(question)}
            if other:
                translated = await self._translate(question, other.pop())
                if translated:
                    hits2, support2 = retriever.retrieve(chunks, translated, self.top_k)
                    if support2 > support:
                        log.info("Поиск по переводу вопроса: %r", translated)
                        hits, support = hits2, support2
        # Порог по покрытию темы: если фрагменты не покрывают вопрос — честный отказ.
        # С LLM порог ниже: перефразы без общих слов с лекцией отдаём модели,
        # а она сама отвечает NO_DATA, если ответа во фрагментах нет.
        threshold = MIN_SUPPORT_LLM if self.llm.enabled else MIN_SUPPORT
        if not hits or support < threshold:
            return Answer(text="", found=False, grounded=True, mode="retrieval")

        if self.llm.enabled:
            try:
                return await self._llm_answer(question, hits, dialog)
            except LLMError as exc:
                log.warning("LLM недоступна, переключаюсь на экстрактивный ответ: %s", exc)
                if support < MIN_SUPPORT:
                    return Answer(text="", found=False, grounded=True, mode="retrieval")
        return self._extractive_answer(question, hits)

    async def _translate(self, question: str, lang: str) -> str:
        try:
            text = await self.llm.chat(
                [{"role": "system", "content": TRANSLATE.format(lang=LANG_NAMES.get(lang, lang))},
                 {"role": "user", "content": question}],
                temperature=0.0, max_tokens=120,
            )
        except LLMError as exc:
            log.warning("Не удалось перевести вопрос: %s", exc)
            return ""
        return text.strip().strip('"«»')

    async def _llm_answer(
        self, question: str, hits: list[retriever.Hit], dialog: list[tuple[str, str]],
    ) -> Answer:
        context = "\n\n".join(
            f"[{i}] ({h.chunk.source}{' · конспект студента' if h.chunk.own else ''})\n{h.chunk.text}"
            for i, h in enumerate(hits, start=1)
        )
        messages = [{"role": "system", "content": QA_SYSTEM}]
        for q, a in dialog[-2:]:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a[:800]})
        messages.append({
            "role": "user",
            "content": f"Фрагменты материалов:\n{context}\n\nВопрос студента: {question}",
        })
        text = await self.llm.chat(messages, temperature=0.1)
        return self._verify(text, hits)

    def _verify(self, text: str, hits: list[retriever.Hit]) -> Answer:
        """Критик: проверяет отказ, ссылки на источники и опору ответа на фрагменты."""
        if NO_DATA in text.upper() and len(text) < 60:
            return Answer(text="", found=False, mode="llm")
        text = text.replace(NO_DATA, "").strip()
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        if not cited:
            # Ни одной ссылки на фрагмент — модель ответила из общих знаний
            log.info("Критик отклонил ответ: нет ссылок на фрагменты")
            return Answer(text="", found=False, grounded=False, mode="ungrounded")
        sources = []
        for n in cited:
            src = f"[{n}] {hits[n - 1].chunk.source}"
            if src not in sources:
                sources.append(src)
        cited_hits = [hits[n - 1] for n in cited]
        context = " ".join(h.chunk.text for h in hits)
        ctx_tokens = set(retriever.tokenize(context))
        ans_tokens = [t for t in retriever.tokenize(re.sub(r"\[\d+\]", "", text)) if len(t) > 3]
        grounding = (sum(t in ctx_tokens for t in ans_tokens) / len(ans_tokens)) if ans_tokens else 1.0
        # Если ответ на языке фрагментов, а их слов в нём почти нет — модель отвечала из общих
        # знаний и лишь приписала ссылку. Для перевода (рус. ответ по англ. лекции) это не работает.
        same_language = all(language(h.chunk.text) == language(text) for h in cited_hits)
        if same_language and grounding < REJECT_GROUNDING:
            log.info("Критик отклонил ответ: опора на фрагменты %.2f", grounding)
            return Answer(text="", found=False, grounded=False, mode="ungrounded")
        return Answer(text=text, sources=sources, grounded=grounding >= MIN_GROUNDING, mode="llm")

    def _extractive_answer(self, question: str, hits: list[retriever.Hit]) -> Answer:
        # На вопрос «что такое X» лучший ответ — предложение-определение из лекции
        wants_definition = bool(_DEFINITION_QUESTION.search(question))
        scored: list[tuple[float, int, str]] = []
        for i, h in enumerate(hits, start=1):
            for s in sentences(h.chunk.text):
                cov = retriever.coverage(question, s)
                if cov > 0:
                    bonus = 0.3 if wants_definition and _DEFINITION_SENTENCE.search(s) else 0.0
                    if h.chunk.own:
                        bonus += 0.2            # конспект студента важнее встроенных курсов
                    scored.append((cov + bonus + 0.03 * (len(hits) - i), i, s))
        scored.sort(reverse=True)
        picked = scored[:3] or [(0, 1, hits[0].chunk.text[:400])]
        lines = [f"• {s} [{i}]" for _, i, s in picked]
        cited = list(dict.fromkeys(i for _, i, _ in picked))   # первым — источник лучшего предложения
        sources = [f"[{i}] {hits[i - 1].chunk.source}" for i in cited]
        return Answer(text="\n".join(lines), sources=sources, grounded=True, mode="extractive")


# =====================================================================
# Агент общих знаний: вопрос по учёбе, ответа на который нет в материалах
# =====================================================================
NOT_STUDY = "НЕ_ПО_УЧЁБЕ"
GENERAL_SYSTEM = (
    "Ты — ВАСь, помощник студента технического вуза. В учебных материалах студента ответа "
    "на этот вопрос нет, поэтому отвечай из общих знаний: объясняй простым языком, по-русски, "
    "по шагам, с примером (для программирования — с коротким кодом). Если не уверен в факте, "
    "так и скажи. Если вопрос не относится к учёбе (бытовые темы, новости, курсы валют и т.п.), "
    f"ответь ровно одним словом: {NOT_STUDY}."
)


class GeneralAgent:
    """Отвечает через GigaChat без опоры на материалы — только когда в них ответа нет.

    Такой ответ бот всегда помечает: источника нет, его стоит перепроверить.
    """

    def __init__(self, llm: GigaChatClient, enabled: bool = True) -> None:
        self.llm = llm
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled and self.llm.enabled

    async def answer(self, question: str, dialog: list[tuple[str, str]] | None = None) -> Answer:
        started = time.perf_counter()
        result = Answer(text="", found=False, grounded=False, mode="general")
        if self.enabled:
            messages = [{"role": "system", "content": GENERAL_SYSTEM}]
            for q, a in (dialog or [])[-2:]:
                messages.append({"role": "user", "content": q})
                messages.append({"role": "assistant", "content": a[:800]})
            messages.append({"role": "user", "content": question})
            try:
                text = await self.llm.chat(messages, temperature=0.3, max_tokens=1200)
                if NOT_STUDY not in text.upper():
                    result = Answer(text=text.strip(), found=True, grounded=False, mode="general")
            except LLMError as exc:
                log.warning("GigaChat не ответил на общий вопрос: %s", exc)
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result


# =====================================================================
# Агент конспектов: иерархическая суммаризация (блоки → общий конспект)
# =====================================================================
SUMMARY_BLOCK = (
    "Составь краткий конспект фрагмента лекции: 3–6 пунктов, только ключевые определения, "
    "факты и формулы из текста. Ничего не добавляй от себя. Пиши по-русски, пункты начинай с «•»."
)
SUMMARY_FINAL = (
    "Объедини частичные конспекты в один структурированный конспект лекции: "
    "заголовки разделов, под ними пункты «•», в конце блок «Главное» из 3 пунктов. "
    "Используй только то, что есть в частичных конспектах. Пиши по-русски."
)


class SummaryAgent:
    def __init__(self, llm: GigaChatClient, block_chars: int = 3500, max_blocks: int = 8) -> None:
        self.llm = llm
        self.block_chars = block_chars
        self.max_blocks = max_blocks

    def _blocks(self, chunks: list[Chunk]) -> list[tuple[str, str]]:
        """Группирует фрагменты в блоки, сохраняя диапазон страниц/слайдов."""
        total = sum(len(c.text) for c in chunks)
        size = max(self.block_chars, total // self.max_blocks + 1)
        blocks: list[tuple[str, str]] = []
        cur: list[Chunk] = []
        for c in chunks:
            if cur and sum(len(x.text) for x in cur) + len(c.text) > size:
                blocks.append(self._pack(cur))
                cur = []
            cur.append(c)
        if cur:
            blocks.append(self._pack(cur))
        return blocks

    @staticmethod
    def _pack(group: list[Chunk]) -> tuple[str, str]:
        first, last = group[0].location, group[-1].location
        loc = first if first == last else f"{first} – {last}"
        seen, parts = set(), []
        for c in group:
            if c.text not in seen:
                seen.add(c.text)
                parts.append(c.text)
        return loc, "\n".join(parts)

    async def summarize(self, chunks: list[Chunk]) -> tuple[str, str]:
        """Возвращает (текст конспекта, режим)."""
        blocks = self._blocks(chunks)
        if self.llm.enabled:
            try:
                partial = []
                for loc, text in blocks:
                    part = await self.llm.chat(
                        [{"role": "system", "content": SUMMARY_BLOCK},
                         {"role": "user", "content": text[:6000]}],
                        temperature=0.2, max_tokens=600,
                    )
                    partial.append(f"({loc})\n{part}")
                if len(partial) == 1:
                    return f"{partial[0]}", "llm"
                final = await self.llm.chat(
                    [{"role": "system", "content": SUMMARY_FINAL},
                     {"role": "user", "content": "\n\n".join(partial)[:12000]}],
                    temperature=0.2, max_tokens=1500,
                )
                return final, "llm"
            except LLMError as exc:
                log.warning("LLM недоступна, экстрактивный конспект: %s", exc)
        return self._extractive(self._by_location(chunks)), "extractive"

    @staticmethod
    def _by_location(chunks: list[Chunk], max_groups: int = 15) -> list[tuple[str, str]]:
        """Для экстрактивного конспекта — по разделу/странице, а не крупными блоками."""
        groups: dict[str, list[Chunk]] = {}
        for c in chunks:
            groups.setdefault(c.location, []).append(c)
        items = list(groups.values())
        step = max(1, -(-len(items) // max_groups))          # ceil
        return [
            SummaryAgent._pack([c for g in items[i:i + step] for c in g])
            for i in range(0, len(items), step)
        ]

    @staticmethod
    def _extractive(blocks: list[tuple[str, str]], per_block: int = 2) -> str:
        all_text = " ".join(t for _, t in blocks)
        freq = Counter(retriever.tokenize(all_text))
        out = []
        for loc, text in blocks:
            sents = sentences(text)
            if not sents:
                continue
            ranked = sorted(
                sents,
                key=lambda s: sum(freq[t] for t in set(retriever.tokenize(s)))
                / (len(retriever.tokenize(s)) + 5) ** 0.5,
                reverse=True,
            )[:per_block]
            ordered = [s for s in sents if s in ranked]   # сохраняем порядок изложения
            out.append(f"📍 {loc}\n" + "\n".join(f"• {s}" for s in ordered))
        return "\n\n".join(out)


# =====================================================================
# Экзаменационный агент: вопросы для самопроверки и проверка ответов
# =====================================================================
@dataclass
class QuizQuestion:
    question: str
    answer: str
    topic: str
    doc_id: int
    kind: str = "open"     # open | cloze
    difficulty: float = 1.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


QUIZ_GEN = (
    "По фрагменту учебного материала составь ОДИН вопрос для самопроверки студента и "
    "краткий эталонный ответ (1–2 предложения) строго по тексту. "
    'Верни только JSON без пояснений: {"question": "...", "answer": "..."}'
)
QUIZ_CHECK = (
    "Ты проверяешь ответ студента по эталону. Оцени смысловое совпадение от 0 до 1 "
    "(1 — полностью верно, 0.5 — частично, 0 — неверно). Дай короткий комментарий (1 предложение), "
    'что упущено. Верни только JSON: {"score": 0.0, "comment": "..."}'
)

_DEF_PATTERN = re.compile(
    r"^\s*([А-ЯЁA-Z][\w\s\-()«»]{2,60}?)\s+(?:—|–|-)\s+(?:это\s+)?(.{15,})$"
)


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("JSON не найден")
    return json.loads(match.group(0))


class ExamAgent:
    def __init__(self, llm: GigaChatClient) -> None:
        self.llm = llm

    async def generate(self, chunks: list[Chunk], n: int) -> list[QuizQuestion]:
        candidates = [c for c in chunks if len(c.text) > 200] or chunks
        picked = random.sample(candidates, k=min(n, len(candidates)))
        picked.sort(key=lambda c: c.difficulty)      # от простых тем к сложным
        questions: list[QuizQuestion] = []
        for chunk in picked:
            q = None
            if self.llm.enabled:
                try:
                    raw = await self.llm.chat(
                        [{"role": "system", "content": QUIZ_GEN},
                         {"role": "user", "content": chunk.text[:3000]}],
                        temperature=0.5, max_tokens=300,
                    )
                    data = _parse_json(raw)
                    if data.get("question") and data.get("answer"):
                        q = QuizQuestion(str(data["question"]), str(data["answer"]),
                                         chunk.source, chunk.doc_id, difficulty=chunk.difficulty)
                except (LLMError, ValueError, json.JSONDecodeError) as exc:
                    log.warning("Не удалось сгенерировать вопрос через LLM: %s", exc)
            q = q or self._offline_question(chunk, chunks)
            if q:
                q.difficulty = chunk.difficulty
                questions.append(q)
        return questions

    @staticmethod
    def _offline_question(chunk: Chunk, all_chunks: list[Chunk]) -> QuizQuestion | None:
        sents = sentences(chunk.text)
        # 1) Определения вида «Термин — это ...» → «Что такое термин?»
        for s in sents:
            m = _DEF_PATTERN.match(s)
            if m:
                term = m.group(1).strip()
                return QuizQuestion(f"Что такое «{term}»?", s, chunk.source, chunk.doc_id)
        # 2) Вопрос-пропуск: скрываем самое «редкое» значимое слово предложения
        if not sents:
            return None
        doc_freq = Counter()
        for c in all_chunks:
            doc_freq.update(set(retriever.tokenize(c.text)))
        best_sent, best_word, best_rarity = None, None, -1.0
        for s in sents[:8]:
            for w in re.findall(r"[А-ЯЁа-яёA-Za-z]{5,}", s):
                stem = retriever.tokenize(w)
                if not stem:
                    continue
                rarity = 1.0 / doc_freq.get(stem[0], 1)
                if rarity > best_rarity:
                    best_sent, best_word, best_rarity = s, w, rarity
        if not best_sent or not best_word:
            return None
        blanked = re.sub(rf"\b{re.escape(best_word)}\b", "_____", best_sent, count=1)
        return QuizQuestion(
            f"Вставьте пропущенное слово:\n«{blanked}»", best_word, chunk.source,
            chunk.doc_id, kind="cloze",
        )

    async def check(self, q: QuizQuestion, user_answer: str) -> tuple[float, str]:
        """Возвращает (оценка 0..1, комментарий)."""
        if q.kind == "cloze":
            ok = retriever.tokenize(user_answer)[:1] == retriever.tokenize(q.answer)[:1]
            return (1.0, "") if ok else (0.0, "")
        if self.llm.enabled:
            try:
                raw = await self.llm.chat(
                    [{"role": "system", "content": QUIZ_CHECK},
                     {"role": "user", "content":
                         f"Вопрос: {q.question}\nЭталон: {q.answer}\nОтвет студента: {user_answer}"}],
                    temperature=0.0, max_tokens=200,
                )
                data = _parse_json(raw)
                score = max(0.0, min(1.0, float(data.get("score", 0))))
                return score, str(data.get("comment", ""))
            except (LLMError, ValueError, TypeError, json.JSONDecodeError) as exc:
                log.warning("Проверка через LLM не удалась, использую сравнение слов: %s", exc)
        ref = {t for t in retriever.tokenize(q.answer) if len(t) > 3}
        got = set(retriever.tokenize(user_answer))
        overlap = len(ref & got) / len(ref) if ref else 0.0
        score = 1.0 if overlap >= 0.5 else 0.5 if overlap >= 0.25 else 0.0
        return score, ""
