"""Автоматический набор вопросов по определениям из лекций → eval/testset_auto.json.

Запуск (из корня проекта, после python -m eval.fetch_sources):
    python -m eval.make_questions

Как строится вопрос:
* «Резонансом называется явление …»       → «Что называется резонансом?»
* «Граф называется регулярным, если …»     → «Какой граф называется регулярным?»
* «Вращающаяся часть называется ротором»   → «Как называется вращающаяся часть?»
* «Явление … называется резонансом.»       → «Что называют резонансом?»
* «Хеш-таблица — это структура данных …»    → «Что такое хеш-таблица?»
* «Definition. A graph is …» (явное)        → «What is a graph?»
* «… is called the determinant of A.»       → «What is meant by the determinant of A?»

Эталон — 2 самых редких содержательных слова из определения (основа слова, чтобы
засчитывать и перефраз LLM). Ответ засчитывается, если в нём есть хотя бы одно.
Набор шире ручного, но проще: вопросы всегда «что такое X». Поэтому в отчёте он идёт отдельно.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from bot.services.agents import sentences
from bot.services.library import Course, parse_course, source_files

HERE = Path(__file__).resolve().parent
PER_LECTURE = 3
PER_SOURCE = 40

DEF_PREFIX = re.compile(r"^(?:Определение|Definition)\s*[\d.]*\s*(?:\([^)]{1,40}\))?\s*[:.]?\s*", re.I)
RU_CALLED = re.compile(
    r"^(?P<left>[А-ЯЁ][а-яёА-ЯЁ\- ]{2,60}?)\s+называ(?:ется|ются|ют)\s+(?P<right>[^.]{3,260})"
)
RU_TERM_LAST = re.compile(
    r"^(?P<def>[А-ЯЁ][^.]{25,260}?)\s+(?:называ(?:ется|ются|ют)|будем называть)\s+"
    r"(?P<term>[а-яёА-ЯЁ\- ]{3,60}?)\s*[.;:]?$"
)
RU_DASH = re.compile(r"^(?P<term>[А-ЯЁ][а-яёА-ЯЁ\- ]{2,50}?)\s+[—–]\s+это\s+(?P<def>[^.]{20,260})")
EN_DEFINITION = re.compile(
    r"^(?:An?|The)\s+(?P<term>[a-z][a-z\- ]{2,40}?)\s+is\s+(?:an?|the|any|said)\s+(?P<def>[^.]{20,260})"
)
EN_CALLED = re.compile(
    r"^(?P<def>[A-Z][^.]{25,260}?)\s+(?:is|are)\s+called\s+(?P<term>(?:an?\s+|the\s+)?[a-zA-Z\- ]{3,40}?)\s*[.,;]?$"
)
BAD_START = re.compile(r"^(это|он|она|оно|они|такой|такая|такое|такие|этот|эта|все|каждый|также|его|её|ее|"
                       r"this|it|these|that|such|also)\b", re.I)
INSTRUMENTAL = ("ом", "ем", "ём", "ой", "ей", "ым", "им", "ами", "ями", "ыми", "ими", "ью", "ию")
ADJ_INSTRUMENTAL = ("ым", "им", "ыми", "ими")
STOP_RU = set("который которая которые которого является являются такой такая также между может можно "
              "будет если тогда только более менее всегда числа число".split())
STOP_EN = set("which where there their these those other about between because always called "
              "number numbers value values given every under".split())


def _letters_share(text: str) -> float:
    return sum(c.isalpha() or c in " -" for c in text) / max(len(text), 1)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" ,;:")


def _ok_term(term: str) -> bool:
    words = term.split()
    if not words or len(words) > 6 or BAD_START.match(term) or _letters_share(term) < 0.95:
        return False
    # одно слово-прилагательное («расходящимся», «регулярным») — не термин
    return not (len(words) == 1 and words[0].lower().endswith(ADJ_INSTRUMENTAL))


def _lower_first(text: str) -> str:
    return text[0].lower() + text[1:]


def definitions(sentence: str, lang: str) -> list[tuple[str, str, str]]:
    """(вопрос, термин, определение) для предложения-определения."""
    s = _clean(sentence)
    explicit = bool(DEF_PREFIX.match(s)) and DEF_PREFIX.match(s).end() > 0
    s = DEF_PREFIX.sub("", s)
    if not s:
        return []
    if lang == "ru":
        m = RU_CALLED.match(s)
        if m:
            left, right = _clean(m.group("left")), _clean(m.group("right"))
            first = left.split()[-1].lower()
            if first.endswith(INSTRUMENTAL):
                # «Резонансом называется явление …» → «Что называется резонансом?»
                # Берём только хвост из слов в творительном падеже: перед ним бывает мусор заголовков
                words = left.split()
                tail = []
                for w in reversed(words):
                    if not w.lower().endswith(INSTRUMENTAL) and tail:
                        break
                    tail.insert(0, w)
                left = " ".join(tail)
                term, definition, ask = left, right, f"Что называется {_lower_first(left)}?"
            else:
                # «Граф называется регулярным, если …» / «Вращающаяся часть называется ротором»
                cond = re.search(r",\s*(?:если|когда)\s+", right)
                term, condition = (right[:cond.start()], right[cond.end():]) if cond else (right, "")
                term = _clean(re.split(r"[,(]", term)[0])
                if condition:
                    term, definition = term, condition
                    ask = f"Когда {_lower_first(left)} называется {term}?"
                else:
                    term, definition = left, term
                    ask = f"Как называется {_lower_first(left)}?"
            if _ok_term(term) and _letters_share(definition) >= 0.75 and len(definition) >= 3:
                return [(ask, term, definition)]
        for pattern, template in ((RU_DASH, "Что такое {}?"), (RU_TERM_LAST, "Что называют {}?")):
            m = pattern.match(s)
            if m:
                term, definition = _clean(m.group("term")), _clean(m.group("def"))
                if _ok_term(term) and not BAD_START.match(definition) and _letters_share(definition) >= 0.75:
                    return [(template.format(_lower_first(term)), term, definition)]
        return []
    m = EN_CALLED.match(s)
    if m:
        term, definition = _clean(m.group("term")), _clean(m.group("def"))
        if _ok_term(term) and not BAD_START.match(definition) and _letters_share(definition) >= 0.75 \
                and "called" not in definition:
            return [(f"What is meant by {term}?", term, definition)]
    m = EN_DEFINITION.match(s)
    if m and explicit:                 # «A … is …» берём только из явных «Definition N.»
        term, definition = _clean(m.group("term")), _clean(m.group("def"))
        if _ok_term(term) and _letters_share(definition) >= 0.75:
            return [(f"What is a {term}?", term, definition)]
    return []


def keywords(definition: str, term: str, freq: Counter, lang: str) -> list[str]:
    stop = STOP_RU if lang == "ru" else STOP_EN
    term_words = {w.lower() for w in re.findall(r"\w+", term)}
    words = [w.lower() for w in re.findall(r"[a-zA-Zа-яА-ЯёЁ]{6,}", definition)]
    candidates = [w for w in dict.fromkeys(words) if w not in stop and w not in term_words]
    # редкие слова — самые информативные; слишком частые («величина», «function») — не эталон
    candidates = [w for w in candidates if freq[w] <= 300]
    candidates.sort(key=lambda w: freq[w])
    # основа слова (без окончания), чтобы засчитывать и другие формы
    return [w[: max(5, len(w) - 2)] for w in candidates[:2]]


def main() -> None:
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    corpus: list[tuple[dict, str, str]] = []
    for src in sources:
        files = [(label, path) for label, path in source_files(src) if path.exists()]
        _, pairs = parse_course(Course(src["id"], files))
        corpus += [(src, loc, text) for loc, text in pairs]
    freq = Counter(w.lower() for _, _, text in corpus for w in re.findall(r"[a-zA-Zа-яА-ЯёЁ]{6,}", text))

    questions, seen_terms = [], set()
    per_lecture: Counter = Counter()
    per_source: Counter = Counter()
    for src, loc, text in corpus:
        lecture = loc.split(", стр.")[0].split(", раздел")[0]
        for sent in sentences(text):
            if per_lecture[(src["id"], lecture)] >= PER_LECTURE or per_source[src["id"]] >= PER_SOURCE:
                break
            for question, term, definition in definitions(sent, src.get("lang", "ru")):
                key = term.lower()
                kws = keywords(definition, term, freq, src.get("lang", "ru"))
                if key in seen_terms or not kws or any(k in question.lower() for k in kws):
                    continue
                seen_terms.add(key)
                per_lecture[(src["id"], lecture)] += 1
                per_source[src["id"]] += 1
                questions.append({
                    "q": question, "source": src["id"], "loc": [loc], "type": "auto",
                    "lang": src.get("lang", "ru"), "keywords": kws, "reference": definition[:200],
                })
    out = HERE / "testset_auto.json"
    out.write_text("[\n" + ",\n".join("  " + json.dumps(q, ensure_ascii=False) for q in questions) + "\n]\n",
                   encoding="utf-8")
    print(f"Вопросов: {len(questions)} → {out.relative_to(HERE.parent)}")
    for sid, n in per_source.most_common():
        print(f"  {sid:24} {n}")


if __name__ == "__main__":
    main()
