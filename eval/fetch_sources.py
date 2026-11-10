"""Скачивает лекции вузов для тестового датасета и встроенных курсов в eval/sources/.

Запуск (из корня проекта):  python -m eval.fetch_sources

Список источников — eval/sources.json. Источник — либо один файл (`url` + `file`),
либо курс из нескольких лекций (`lectures`: [{title, url, file}, …]).
Сами файлы в репозиторий не попадают (eval/sources/ в .gitignore): у большинства
лекций нет открытой лицензии, поэтому мы храним только ссылки на официальные
страницы вузов, а файлы каждый скачивает сам.

Особые случаи:
* MIT OpenCourseWare: ссылка ведёт на страницу ресурса, PDF ищется на ней;
* HTML-конспекты (Harvard CS50, вики ИТМО) переводятся в Markdown с заголовками,
  чтобы бот ссылался на раздел, а не на всю страницу.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import httpx

HERE = Path(__file__).resolve().parent
OUT = HERE / "sources"
HEADERS = {"User-Agent": "Mozilla/5.0 (VAS eval dataset fetcher)"}
CONTENT_IDS = {"mw-content-text", "bodycontent", "content"}
SKIP_CLASSES = {"toc", "mw-editsection", "navbox", "printfooter", "catlinks", "mw-jump-link"}
VOID = {"br", "img", "hr", "meta", "link", "input", "source", "wbr", "col"}
SLOW_HOSTS = {"neerc.ifmo.ru"}      # ограничивают частоту запросов: по одной странице с паузой


class _NotesToMarkdown(HTMLParser):
    """Минимальный HTML → Markdown: заголовки, абзацы, списки, код, формулы из alt."""

    BLOCK = {"p", "li", "pre", "h1", "h2", "h3", "h4", "tr", "dd", "dt", "blockquote"}
    SKIP_TAGS = {"script", "style", "nav", "header", "footer", "noscript"}

    def __init__(self, whole_page: bool = False) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.buf: list[str] = []
        self.stack: list[tuple[str, bool]] = []    # (тег, пропускать ли содержимое)
        self.in_main = whole_page

    def _skipping(self) -> bool:
        return bool(self.stack) and self.stack[-1][1]

    def handle_starttag(self, tag: str, attrs) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag in ("main", "article") or a.get("id", "").lower() in CONTENT_IDS:
            self.in_main = True
        if tag == "img" and a.get("alt") and self.in_main and not self._skipping():
            self.buf.append(f" {a['alt']} ")     # формулы MediaWiki лежат в alt картинок
        if tag in VOID:
            return
        classes = set(a.get("class", "").split())
        skip = self._skipping() or tag in self.SKIP_TAGS or bool(classes & SKIP_CLASSES) \
            or a.get("id", "") in SKIP_CLASSES
        if tag in self.BLOCK:
            self._flush()
        self.stack.append((tag, skip))

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        if tag in self.BLOCK:
            prefix = {"h1": "# ", "h2": "# ", "h3": "## ", "h4": "## ", "li": "- ", "pre": "    "}.get(tag, "")
            if not self._skipping():
                self._flush(prefix)
            else:
                self.buf = []
        while self.stack:                            # закрываем до парного тега
            if self.stack.pop()[0] == tag:
                break

    def handle_data(self, data: str) -> None:
        if self.in_main and not self._skipping():
            self.buf.append(data)

    def _flush(self, prefix: str = "") -> None:
        text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        self.buf = []
        if text:
            self.parts.append(prefix + text)

    def markdown(self) -> str:
        self._flush()
        return "\n\n".join(self.parts)


def html_to_markdown(raw: str) -> str:
    parser = _NotesToMarkdown()
    parser.feed(raw)
    md = parser.markdown()
    if not md.strip():                     # на странице нет основного блока — берём всё
        parser = _NotesToMarkdown(whole_page=True)
        parser.feed(raw)
        md = parser.markdown()
    return html.unescape(md)


def _resolve_pdf(url: str, client: httpx.Client) -> str:
    """У MIT OCW ссылка ведёт на страницу ресурса — достаём с неё сам PDF."""
    if "ocw.mit.edu" not in url or url.lower().endswith(".pdf"):
        return url
    page = client.get(url)
    page.raise_for_status()
    pdfs = re.findall(r'href="([^"]+\.pdf)"', page.text)
    if not pdfs:
        raise ValueError(f"на странице {url} нет PDF")
    return urljoin(str(page.url), pdfs[0])


def _get(url: str, client: httpx.Client) -> httpx.Response:
    """GET с повтором при 429/5xx: вики ИТМО отвечает 429, если спрашивать часто."""
    for attempt in range(5):
        resp = client.get(url)
        if resp.status_code not in (429, 500, 502, 503, 504):
            return resp
        wait = float(resp.headers.get("Retry-After", 0) or 0) or 5 * (attempt + 1)
        time.sleep(min(wait, 60))
    return resp


def fetch_file(url: str, file: str, client: httpx.Client) -> str:
    target = OUT / file
    if target.exists() and target.stat().st_size > 0:
        return "есть"
    target.parent.mkdir(parents=True, exist_ok=True)
    if any(host in url for host in SLOW_HOSTS):
        time.sleep(2)
    if target.suffix == ".md":
        resp = _get(url, client)
        resp.raise_for_status()
        md = html_to_markdown(resp.text)
        if len(md) < 200:
            raise ValueError(f"{url}: на странице почти нет текста")
        target.write_text(md, encoding="utf-8")
    else:
        resp = _get(_resolve_pdf(url, client), client)
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            raise ValueError(f"{url} вернул не PDF ({resp.headers.get('content-type')})")
        target.write_bytes(resp.content)
    return f"скачан ({target.stat().st_size // 1024} КБ)"


def files_of(source: dict) -> list[tuple[str, str]]:
    if "lectures" in source:
        return [(lec["url"], lec["file"]) for lec in source["lectures"]]
    return [(source["url"], source["file"])]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    failed: list[str] = []
    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=90) as client:
        for source in sources:
            items = files_of(source)

            def job(item: tuple[str, str]) -> tuple[str, str]:
                url, file = item
                try:
                    return file, fetch_file(url, file, client)
                except (httpx.HTTPError, ValueError) as exc:
                    return file, f"ОШИБКА {exc}"

            slow = any(host in items[0][0] for host in SLOW_HOSTS)
            with ThreadPoolExecutor(max_workers=1 if slow else 6) as pool:
                results = list(pool.map(job, items))
            errors = [f for f, status in results if status.startswith("ОШИБКА")]
            failed += errors
            new = sum(status.startswith("скачан") for _, status in results)
            print(f"{source['university']}: {source['title']} — файлов {len(items)}, "
                  f"новых {new}, ошибок {len(errors)}")
            for f, status in results:
                if status.startswith("ОШИБКА"):
                    print(f"    {f}: {status}")
    if failed:
        print(f"\nНе скачано файлов: {len(failed)}. Остальные лекции можно использовать.")
    print(f"Готово: {len(sources)} источников в {OUT.relative_to(HERE.parent)}")
    sys.exit(1 if failed and len(failed) == sum(len(files_of(s)) for s in sources) else 0)


if __name__ == "__main__":
    main()
