"""Оценка качества ВАСи на датасете из лекций вузов.

Запуск (из корня проекта):
    python -m eval.fetch_sources       # один раз: скачать лекции в eval/sources/
    python -m eval.make_questions      # пересобрать автоматические вопросы (по желанию)
    python -m eval.run_eval            # поиск + экстрактивные ответы (без LLM)
    python -m eval.run_eval --llm      # с GigaChat (нужен GIGACHAT_API_KEY в .env)
    python -m eval.run_eval -v         # плюс разбор каждого промаха

Датасет: лекции МФТИ, НИЯУ МИФИ, МГТУ, ИТМО, MIT, Harvard, Oxford, Stanford
(список — eval/sources.json) по 9 предметам; все загружаются вместе, как у одного студента.

Наборы вопросов:
* eval/testset.json       — «золотой» набор, вопросы составлены вручную по реальным страницам
  (поле «alt» — другие лекции, где тоже есть ответ);
* eval/testset_auto.json  — автоматический набор: вопросы по определениям из лекций
  (python -m eval.make_questions), шире по охвату, но проще по формулировкам.

Типы вопросов: direct (близко к тексту), paraphrase (другими словами), cross_lang
(по-русски к английской лекции), auto (автоматический), out_of_scope и near_miss (ответа нет).

Метрики (как в презентации): recall@5, точность источника, точность ответа,
ложные отказы, корректные отказы, время ответа p95.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from collections import defaultdict
from pathlib import Path

from bot.config import settings
from bot.db import Chunk
from bot.services import retriever
from bot.services.agents import QAAgent
from bot.services.library import Course, parse_course, source_files
from bot.services.llm import GigaChatClient

HERE = Path(__file__).resolve().parent
TYPES = ("direct", "paraphrase", "cross_lang")
SEMESTER_BANDS = {1: "1–2 семестр", 2: "1–2 семестр", 3: "3–4 семестр", 4: "3–4 семестр",
                  5: "5–6 семестр", 6: "5–6 семестр"}


def load_sources() -> list[dict]:
    return json.loads((HERE / "sources.json").read_text(encoding="utf-8"))


def load_chunks(sources: list[dict]) -> list[Chunk]:
    missing = [s["id"] for s in sources if not any(p.exists() for _, p in source_files(s))]
    if missing:
        raise SystemExit(f"Нет файлов лекций: {', '.join(missing)}. Запустите: python -m eval.fetch_sources")
    chunks: list[Chunk] = []
    for doc_id, src in enumerate(sources, start=1):
        files = [(label, path) for label, path in source_files(src) if path.exists()]
        _, pairs = parse_course(Course(src["id"], files, src.get("semester"), src.get("subject")))
        for i, (loc, text) in enumerate(pairs):
            chunks.append(Chunk(len(chunks), doc_id, src["id"], loc, text,
                                semester=src.get("semester"), position=i / max(len(pairs) - 1, 1)))
    return chunks


def load_questions(include_auto: bool) -> list[dict]:
    questions = json.loads((HERE / "testset.json").read_text(encoding="utf-8"))
    for q in questions:
        q.setdefault("set", "gold")
    auto = HERE / "testset_auto.json"
    if include_auto and auto.exists():
        for q in json.loads(auto.read_text(encoding="utf-8")):
            q["set"] = "auto"
            questions.append(q)
    return questions


def norm(text: str) -> str:
    return text.lower().replace("ё", "е").replace("−", "-").replace("–", "-")


def loc_ok(location: str, expected: list[str]) -> bool:
    """«стр. 12» — точно; «Lecture 7, *» — любая страница лекции; «Week 6, «Раздел»» — лекция + раздел."""
    for e in expected:
        if location == e or (e.endswith("*") and location.startswith(e[:-1])):
            return True
        if "«" in e:
            prefix, _, title = e.partition("«")
            if location.startswith(prefix.rstrip(", ").strip()) and f"«{title}" in location:
                return True
    return False


def has_fact(answer: str, keyword: str) -> bool:
    """Есть ли эталонный факт в ответе: точная подстрока или ≥ 2/3 основ его слов.

    Основы — чтобы засчитывать пересказ LLM («резко возрастает амплитуда»
    вместо «резкого возрастания амплитуды»), а не только дословную цитату.
    """
    if norm(keyword) in norm(answer) or norm(keyword).replace(" ", "") in norm(answer).replace(" ", ""):
        return True
    stems = [t for t in retriever.tokenize(keyword) if len(t) > 2]
    if not stems:
        return False
    got = set(retriever.tokenize(answer))
    roots = {t[:5] for t in got if len(t) >= 5}
    hits = sum(t in got or (len(t) >= 5 and t[:5] in roots) for t in stems)
    return hits >= max(1, round(len(stems) * 2 / 3))


def matches(source: str, file: str, expected: list[str]) -> bool:
    name, _, location = source.partition(", ")
    return name == file and loc_ok(location, expected)


def share(hits: int, total: int) -> float:
    return hits / total if total else 0.0


async def run(use_llm: bool, verbose: bool, include_auto: bool, only: set[str] | None = None) -> dict:
    sources = load_sources()
    meta = {s["id"]: s for s in sources}
    chunks = load_chunks(sources)
    testset = load_questions(include_auto)
    if only:
        testset = [q for q in testset if q["q"] in only]
    llm = GigaChatClient(
        settings.gigachat_api_key if use_llm else "", settings.gigachat_scope,
        settings.gigachat_model, settings.gigachat_verify_ssl,
    )
    agent = QAAgent(llm, top_k=settings.top_k)

    groups: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    latencies: list[int] = []
    misses: list[str] = []
    answers: list[dict] = []
    for item in testset:
        res = await agent.answer(item["q"], chunks)
        latencies.append(res.latency_ms)
        kind = item["type"]
        if item["source"] is None:
            g = groups[kind]
            g["n"] += 1
            g["refused"] += not res.found
            answers.append({"q": item["q"], "set": item["set"], "type": kind, "ok": not res.found,
                            "answer": res.text, "sources": res.sources})
            if res.found:
                misses.append(f"[{kind}] ответил вместо отказа: {item['q']}\n    → {res.sources[:1]}")
            continue

        src = meta[item["source"]]
        # Ответ может быть в нескольких лекциях: «alt» — другие допустимые источники
        accepted = [(src["id"], item["loc"])] + [(a["source"], a["loc"]) for a in item.get("alt", [])]
        top = retriever.search(chunks, item["q"], 5)
        recall = any(h.chunk.filename == sid and loc_ok(h.chunk.location, locs)
                     for h in top for sid, locs in accepted)
        source = bool(res.sources) and any(
            matches(res.sources[0].split("] ", 1)[-1], sid, locs) for sid, locs in accepted
        )
        keywords = item["keywords"] + [k for a in item.get("alt", []) for k in a.get("keywords", [])]
        answer_ok = res.found and any(has_fact(res.text, k) for k in keywords)
        answers.append({"q": item["q"], "set": item["set"], "type": kind, "ok": answer_ok,
                        "source_ok": source, "found": res.found, "keywords": keywords,
                        "answer": res.text, "sources": res.sources})
        keys = [item["set"]]
        if item["set"] == "gold":
            keys += [kind, "u:" + src["university"]]
        keys += [f"{item['set']}:s:{src['subject']}", f"{item['set']}:b:{SEMESTER_BANDS.get(src.get('semester'), '7+ семестр')}"]
        for key in keys:
            g = groups[key]
            g["n"] += 1
            g["recall"] += recall
            g["source"] += source
            g["answer"] += answer_ok
            g["false_refusal"] += not res.found
        if not answer_ok and (item["set"] == "gold" or verbose):
            reason = "отказ" if not res.found else ("не тот источник" if not source else "нет ключевого факта")
            misses.append(f"[{item['set']}/{kind}] {reason}: {item['q']}  (ждали {src['id']}, {item['loc']})\n"
                          f"    → {res.sources[:1]}")
    await llm.close()

    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))]

    def block(key: str) -> dict:
        g = groups[key]
        return {
            "n": g["n"],
            "recall@5": share(g["recall"], g["n"]),
            "source_accuracy": share(g["source"], g["n"]),
            "answer_accuracy": share(g["answer"], g["n"]),
            "false_refusals": share(g["false_refusal"], g["n"]),
        }

    def prefixed(prefix: str) -> dict:
        return {k[len(prefix):]: block(k) for k in sorted(groups) if k.startswith(prefix)}

    out_n = groups["out_of_scope"]["n"] + groups["near_miss"]["n"]
    out_ok = groups["out_of_scope"]["refused"] + groups["near_miss"]["refused"]
    mode = "llm" if use_llm else "extractive"
    (HERE / f"answers_{mode}.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    report = {
        "mode": mode,
        "sources": len(sources),
        "lectures": sum(len(source_files(s)) for s in sources),
        "chunks": len(chunks),
        "questions": len(testset),
        "gold": block("gold"),
        "gold_by_type": {k: block(k) for k in TYPES},
        "gold_by_university": prefixed("u:"),
        "gold_by_subject": prefixed("gold:s:"),
        "gold_by_semester": prefixed("gold:b:"),
        "auto": block("auto"),
        "auto_by_subject": prefixed("auto:s:"),
        "auto_by_semester": prefixed("auto:b:"),
        "refusals": {
            "out_of_scope": share(groups["out_of_scope"]["refused"], groups["out_of_scope"]["n"]),
            "near_miss": share(groups["near_miss"]["refused"], groups["near_miss"]["n"]),
            "all": share(out_ok, out_n),
            "n": out_n,
        },
        "latency_p95_ms": p95,
        "latency_median_ms": statistics.median(latencies),
    }
    if verbose or misses:
        print("=== Промахи ===" if verbose else "=== Промахи золотого набора ===")
        print("\n".join(misses[:300]) or "нет")
        print()
    return report


def print_report(r: dict) -> None:
    pct = lambda v: f"{v * 100:5.1f}%"  # noqa: E731
    print(f"Режим: {r['mode']} · источников: {r['sources']} · лекций: {r['lectures']} · "
          f"фрагментов: {r['chunks']} · вопросов: {r['questions']}\n")
    print(f"{'':34} {'n':>5} {'recall@5':>9} {'источник':>9} {'ответ':>7} {'ложн.отказ':>11}")

    def row(name: str, b: dict) -> None:
        print(f"{name:34} {b['n']:>5} {pct(b['recall@5']):>9} {pct(b['source_accuracy']):>9} "
              f"{pct(b['answer_accuracy']):>7} {pct(b['false_refusals']):>11}")

    row("ЗОЛОТОЙ НАБОР (вручную)", r["gold"])
    for title, key in (("тип", "gold_by_type"), ("вуз", "gold_by_university"),
                       ("предмет", "gold_by_subject"), ("уровень", "gold_by_semester")):
        print(f"  — {title}")
        for k, v in r[key].items():
            row(f"    {k}", v)
    if r["auto"]["n"]:
        row("\nАВТОМАТИЧЕСКИЙ НАБОР", r["auto"])
        for title, key in (("предмет", "auto_by_subject"), ("уровень", "auto_by_semester")):
            print(f"  — {title}")
            for k, v in r[key].items():
                row(f"    {k}", v)
    ref = r["refusals"]
    print(f"\nКорректные отказы (n={ref['n']}): всего {pct(ref['all'])} · "
          f"не по учёбе {pct(ref['out_of_scope'])} · близкие темы {pct(ref['near_miss'])}")
    print(f"Время ответа: медиана {r['latency_median_ms']} мс, p95 {r['latency_p95_ms']} мс")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="использовать GigaChat")
    parser.add_argument("--gold-only", action="store_true", help="без автоматического набора")
    parser.add_argument("-v", "--verbose", action="store_true", help="показать все промахи")
    parser.add_argument("--only", help="файл со списком вопросов (по одному в строке) — прогнать только их")
    args = parser.parse_args()
    if args.llm and not settings.llm_enabled:
        raise SystemExit("GIGACHAT_API_KEY не задан в .env")
    only = None
    if args.only:
        only = {line.strip() for line in Path(args.only).read_text(encoding="utf-8").splitlines() if line.strip()}
    report = asyncio.run(run(args.llm, args.verbose, not args.gold_only, only))
    print_report(report)
    out = HERE / f"results_{report['mode']}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСохранено: {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
