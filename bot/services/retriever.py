"""Поиск фрагментов: BM25 по стеммированным словам + лёгкий реранкер.

В MVP вместо векторной БД (Qdrant / pgvector) используется лексический поиск —
он не требует внешних сервисов и работает с русским языком через стеммер Snowball.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import snowballstemmer

from bot.config import settings
from bot.db import Chunk

_ru = snowballstemmer.stemmer("russian")
_en = snowballstemmer.stemmer("english")
# Слова и операторы кода (//, ==, ** …) — отдельные токены: студенты спрашивают и про них
_WORD = re.compile(r"//|==|!=|<=|>=|\*\*|->|[a-zA-Z]\+\+?|[a-zA-Z]#|[a-zA-Zа-яА-ЯёЁ0-9_]+")

# Python-ключевые слова is/in/and/or/for/not намеренно не считаются стоп-словами
STOPWORDS = set(
    """и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
    ее её мне было вот от меня еще ещё нет о из ему теперь когда даже ну вдруг ли если уже или ни
    быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть
    надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто
    этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда
    зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про
    всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том
    нельзя такой им более всегда конечно всю между это как такое какие каких каким расскажи
    объясни скажи пожалуйста почему зачем что-то который которая которые также the a an of to
    are on what how why""".split()
)

# Служебные слова вопросов: не несут темы, поэтому не участвуют в проверке «есть ли ответ»
QUESTION_WORDS = set(
    """делает делать сделать найти находят найдите узнать называют называется означает значит
    отличается отличие отличаются отличия чем способ способы способами устроен устроена устроено
    бывает бывают нужен нужна нужно нужны зачем происходит произойдет случится будет вообще
    сформулируй сформулируйте опиши опишите приведи приведите пример примеры верно ли правда
    почему какой какая какое какие каких каким кто чему чего сколько двумя двух две один одной
    основные основной главное главные вычисляется считается записывается расскажите объясните
    is are was were be does do did what when which who why how mean means""".split()
)


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    if not word[0].isalpha():
        return word
    if re.match(r"[a-z]", word):
        return _en.stemWord(word)
    return _ru.stemWord(word)


def tokenize(text: str) -> list[str]:
    words = [w.lower().replace("ё", "е") for w in _WORD.findall(text)]
    return [
        _stem(w) for w in words
        if w not in STOPWORDS and (len(w) > 1 or w.isdigit())
    ]


def query_terms(text: str) -> list[str]:
    """Термины вопроса, по которым судим, покрывает ли фрагмент тему.

    Слово с заглавной буквы не в начале вопроса — имя или термин («группа Ли»,
    «теория Галуа»), его не выбрасываем, даже если оно совпало со стоп-словом.
    """
    raw = _WORD.findall(text)
    terms = []
    for i, w in enumerate(raw):
        low = w.lower().replace("ё", "е")
        name = i > 0 and w[:1].isupper()
        if name or (low not in STOPWORDS and low not in QUESTION_WORDS and (len(low) > 1 or low.isdigit())):
            terms.append(_stem(low))
    return terms


def _same_root(a: str, b: str, prefix: int = 5) -> bool:
    """Стеммер Snowball иногда даёт разные основы одному корню (разрешения/разрешают)."""
    if a == b:
        return True
    return len(a) >= prefix and len(b) >= prefix and a[:prefix] == b[:prefix]


@dataclass
class Hit:
    chunk: Chunk
    score: float


@lru_cache(maxsize=100_000)
def doc_tokens(text: str) -> tuple[str, ...]:
    """Токены фрагмента. Кэш: тексты встроенных курсов не меняются между вопросами."""
    return tuple(tokenize(text))


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [doc_tokens(c.text) for c in chunks]
        self.avgdl = (sum(len(d) for d in self.docs) / len(self.docs)) if self.docs else 0.0
        # Обратный индекс: термин → [(номер фрагмента, частота)] — поиск не перебирает все фрагменты
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(self.docs):
            for t, f in Counter(d).items():
                self.postings.setdefault(t, []).append((i, f))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self._roots: dict[str, float] | None = None

    def root_idf(self, term: str) -> float | None:
        """Максимальный IDF среди однокоренных терминов (по первым 5 буквам)."""
        if self._roots is None:
            self._roots = {}
            for t, v in self.idf.items():
                if len(t) >= 5:
                    self._roots[t[:5]] = max(v, self._roots.get(t[:5], 0.0))
        return self._roots.get(term[:5]) if len(term) >= 5 else None

    def search(self, query: str, top_n: int = 20) -> list[Hit]:
        q = tokenize(query)
        if not q or not self.docs:
            return []
        scores: dict[int, float] = {}
        norm = self.avgdl or 1
        for t in q:
            idf = self.idf.get(t, 0.0)
            for i, f in self.postings.get(t, ()):
                dl = len(self.docs[i]) or 1
                scores[i] = scores.get(i, 0.0) + idf * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / norm)
                )
        hits = [Hit(self.chunks[i], sc) for i, sc in scores.items() if sc > 0]
        # Конспекты студента попадают в кандидаты для реранкера в первую очередь
        hits.sort(key=lambda h: h.score * own_boost(h.chunk), reverse=True)
        return hits[:top_n]


_INDEX_CACHE: dict[tuple, BM25Index] = {}


def get_index(chunks: list[Chunk]) -> BM25Index:
    """Индекс по набору фрагментов. Пока набор не меняется, индекс не перестраивается."""
    key = tuple((c.doc_id, c.id) for c in chunks)
    index = _INDEX_CACHE.get(key)
    if index is None:
        if len(_INDEX_CACHE) >= 16:
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
        index = _INDEX_CACHE[key] = BM25Index(chunks)
    index.chunks = chunks          # свежие объекты: у них актуальны флаги own
    return index


def own_boost(chunk: Chunk, relevance: float = 1.0) -> float:
    """Множитель для конспектов студента: они важнее встроенных курсов.

    Буст растёт вместе с релевантностью (0..1): конспект, который отвечает на вопрос,
    почти всегда обгоняет курс, а случайное совпадение одного слова — нет.
    """
    if not chunk.own:
        return 1.0
    return 1.0 + (settings.own_materials_boost - 1.0) * relevance


def rerank(query: str, hits: list[Hit], top_k: int) -> list[Hit]:
    """Реранкер: покрытие слов запроса, биграммы и приоритет конспектов студента."""
    q = tokenize(query)
    if not q:
        return hits[:top_k]
    q_set = set(q)
    q_bigrams = set(zip(q, q[1:]))
    max_bm25 = max((h.score for h in hits), default=1.0) or 1.0
    rescored = []
    for h in hits:
        d = doc_tokens(h.chunk.text)
        coverage = len(q_set & set(d)) / len(q_set)
        bigram = (len(q_bigrams & set(zip(d, d[1:]))) / len(q_bigrams)) if q_bigrams else 0.0
        score = 0.6 * (h.score / max_bm25) + 0.3 * coverage + 0.1 * bigram
        rescored.append(Hit(h.chunk, score * own_boost(h.chunk, coverage)))
    rescored.sort(key=lambda h: h.score, reverse=True)
    return rescored[:top_k]


def coverage(query: str, text: str) -> float:
    q = set(query_terms(query)) or set(tokenize(query))
    if not q:
        return 0.0
    d = set(tokenize(text))
    return sum(any(_same_root(t, x) for x in d) for t in q) / len(q)


def support(index: BM25Index, query: str, hits: list[Hit]) -> float:
    """Насколько найденные фрагменты покрывают тему вопроса (0..1).

    Термины взвешены по IDF: редкое слово («коллизия», «декоратор») важнее частого
    («python», «сортировка»). Термин, которого нет во всех материалах, получает
    максимальный вес — если ключевого слова вопроса нигде нет, ответа, скорее всего, тоже нет.
    """
    terms = list(dict.fromkeys(query_terms(query))) or list(dict.fromkeys(tokenize(query)))
    if not terms or not hits:
        return 0.0
    n = len(index.docs)
    max_idf = math.log(1 + (n + 0.5) / 0.5)

    def weight(t: str) -> float:
        if t in index.idf:
            return index.idf[t]
        related = index.root_idf(t)
        return related if related is not None else max_idf

    weights = {t: weight(t) for t in terms}
    total = sum(weights.values()) or 1.0
    best = 0.0
    for h in hits:
        d = set(doc_tokens(h.chunk.text))
        roots = {x[:5] for x in d if len(x) >= 5}
        got = sum(w for t, w in weights.items() if t in d or (len(t) >= 5 and t[:5] in roots))
        best = max(best, got / total)
    return best


def retrieve(chunks: list[Chunk], query: str, top_k: int = 5) -> tuple[list[Hit], float]:
    """Поиск + реранкер + оценка покрытия темы вопроса."""
    index = get_index(chunks)
    hits = rerank(query, index.search(query, top_n=max(20, top_k * 4)), top_k)
    return hits, support(index, query, hits)


def search(chunks: list[Chunk], query: str, top_k: int = 5) -> list[Hit]:
    return retrieve(chunks, query, top_k)[0]
