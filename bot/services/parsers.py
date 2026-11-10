"""Извлечение текста из PDF, DOCX, PPTX, TXT/MD с привязкой к месту в файле."""
from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass

SUPPORTED = {"pdf", "docx", "pptx", "txt", "md"}
logging.getLogger("pypdf").setLevel(logging.ERROR)     # шумит о шрифтах, на текст не влияет


class ParseError(Exception):
    """Файл не удалось прочитать."""


@dataclass
class Unit:
    location: str   # «стр. 3», «слайд 5», «раздел 2»
    text: str


def file_type(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


_LATIN1_HIGH = re.compile(r"[À-ÿ]")
_CYRILLIC = re.compile(r"[а-яА-ЯёЁ]")
# В шрифтах LaTeX (T2A) кавычки «» лежат на позициях, которые cp1251 читает как ѕ и ї
_T2A_QUOTES = str.maketrans({"ѕ": "«", "ї": "»"})
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})


def _fix_mojibake(text: str) -> str:
    """Чинит кириллицу, извлечённую как Latin-1 («Âåêòîðû» → «Векторы»).

    Так выглядят PDF, свёрстанные в LaTeX со старыми кириллическими шрифтами
    без таблицы ToUnicode: байты cp1251 попадают в текст как символы Latin-1.
    """
    high = len(_LATIN1_HIGH.findall(text))
    if high < 20 or high < 0.3 * sum(c.isalpha() for c in text) or _CYRILLIC.search(text[:2000]):
        return text
    fixed = "".join(
        bytes([ord(c)]).decode("cp1251", errors="replace") if 0xA0 <= ord(c) <= 0xFF else c
        for c in text
    )
    return fixed.translate(_T2A_QUOTES)


def _clean(text: str) -> str:
    text = _fix_mojibake(text)
    text = text.translate(_LIGATURES)                # ﬁ → fi: иначе «deﬁnition» не находится поиском
    text = text.replace("­", "")                 # мягкие переносы
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # переносы слов в PDF
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(data: bytes) -> list[Unit]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise ParseError("PDF защищён паролем") from exc
    units = []
    for i, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            units.append(Unit(f"стр. {i}", text))
    return units


def _parse_docx(data: bytes) -> list[Unit]:
    from docx import Document

    doc = Document(io.BytesIO(data))
    units: list[Unit] = []
    title = ""
    buf: list[str] = []
    section = 0

    def flush() -> None:
        nonlocal buf
        text = _clean("\n".join(buf))
        if text:
            loc = f"раздел {section}" + (f" «{title[:60]}»" if title else "")
            units.append(Unit(loc, text))
        buf = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith(("heading", "заголовок", "title")):
            flush()
            section += 1
            title = text
            buf.append(text)
        else:
            if section == 0:
                section = 1
            buf.append(text)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                buf.append(" | ".join(cells))
    flush()
    return units


def _parse_pptx(data: bytes) -> list[Unit]:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(data))
    units = []
    for i, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(notes)
        text = _clean("\n".join(parts))
        if text:
            units.append(Unit(f"слайд {i}", text))
    return units


def _parse_text(data: bytes) -> list[Unit]:
    for enc in ("utf-8", "cp1251"):
        try:
            raw = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ParseError("неизвестная кодировка текста")
    raw = raw.replace("\r\n", "\n").replace("[math]", "").replace("[/math]", "")
    # Разбиваем по заголовкам Markdown, иначе — блоками ~1500 символов
    blocks = re.split(r"\n(?=#{1,3} )", raw)
    if len(blocks) == 1:
        paragraphs = [p for p in raw.split("\n\n") if p.strip()]
        blocks, cur = [], ""
        for p in paragraphs:
            if len(cur) + len(p) > 1500 and cur:
                blocks.append(cur)
                cur = ""
            cur += p + "\n\n"
        if cur.strip():
            blocks.append(cur)
    units = []
    for i, block in enumerate(blocks, start=1):
        text = _clean(block)
        if not text:
            continue
        first = text.splitlines()[0].lstrip("# ").strip()
        loc = f"раздел {i}" + (f" «{first[:60]}»" if block.lstrip().startswith("#") else "")
        units.append(Unit(loc, text.replace("#", "").strip()))
    return units


def parse_file(filename: str, data: bytes) -> list[Unit]:
    ext = file_type(filename)
    if ext not in SUPPORTED:
        raise ParseError(f"формат .{ext or '?'} не поддерживается")
    try:
        if ext == "pdf":
            units = _parse_pdf(data)
        elif ext == "docx":
            units = _parse_docx(data)
        elif ext == "pptx":
            units = _parse_pptx(data)
        else:
            units = _parse_text(data)
    except ParseError:
        raise
    except Exception as exc:  # noqa: BLE001 — повреждённые файлы бросают что угодно
        raise ParseError(f"файл повреждён или имеет неверный формат ({exc.__class__.__name__})") from exc
    if not units:
        raise ParseError("в файле не найден текст (возможно, это скан без текстового слоя)")
    return units


def chunk_units(units: list[Unit], size: int, overlap: int) -> list[tuple[str, str]]:
    """Режем страницы на фрагменты по границам предложений, сохраняя место в файле."""
    chunks: list[tuple[str, str]] = []
    for unit in units:
        text = unit.text
        if len(text) <= size:
            chunks.append((unit.location, text))
            continue
        sentences = re.split(r"(?<=[.!?…])\s+|\n+", text)
        cur = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(cur) + len(sent) + 1 > size and cur:
                chunks.append((unit.location, cur.strip()))
                cur = cur[-overlap:] if overlap else ""
                # не начинаем фрагмент с обрывка слова
                cur = cur[cur.find(" ") + 1:] if " " in cur else ""
            cur += sent + " "
        if cur.strip():
            chunks.append((unit.location, cur.strip()))
    return chunks
