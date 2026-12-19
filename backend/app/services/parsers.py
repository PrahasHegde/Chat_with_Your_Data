"""Turn uploaded files into text.

To support a new format, write a function taking a path and `ParseOptions`, return a list of
`Page`, and decorate it with `@parser(".ext")`. Uploads, the UI's file picker and ingestion all
read the supported extensions from this registry.
"""

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.errors import ParseError, UnsupportedType

logger = logging.getLogger(__name__)

# Pages with less extractable text than this are treated as scans.
MIN_PAGE_CHARS = 20
WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


@dataclass(frozen=True)
class Page:
    text: str
    number: int | None = None  # 1-based; None for formats without pages
    headings: bool = False  # whether the text marks headings like Markdown does


@dataclass(frozen=True)
class ParseOptions:
    tesseract: str | None = None


Parser = Callable[[Path, ParseOptions], list[Page]]
_parsers: dict[str, Parser] = {}


def parser(*extensions: str) -> Callable[[Parser], Parser]:
    def register(function: Parser) -> Parser:
        for extension in extensions:
            _parsers[extension] = function
        return function

    return register


def supported_extensions() -> list[str]:
    return sorted(_parsers)


def parse(path: Path, extension: str, options: ParseOptions) -> list[Page]:
    if extension not in _parsers:
        raise UnsupportedType(f"{extension or 'This file type'} is not supported.")
    pages = _parsers[extension](path, options)
    if not any(page.text.strip() for page in pages):
        raise ParseError("No text was found in this file.")
    return pages


def find_tesseract(configured: str | None) -> str | None:
    """Locate the OCR program, or return None when it is not installed."""
    found = shutil.which(configured or "tesseract")
    if not found and not configured and WINDOWS_TESSERACT.exists():
        found = str(WINDOWS_TESSERACT)
    return found


@parser(".pdf")
def parse_pdf(path: Path, options: ParseOptions) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ParseError("This PDF is password-protected. Remove the password and try again.")
        texts = [page.extract_text() or "" for page in reader.pages]
    except (PyPdfError, ValueError, KeyError, OSError) as error:
        raise ParseError("This PDF is damaged and could not be read.") from error

    scanned = [i for i, content in enumerate(texts) if len(content.strip()) < MIN_PAGE_CHARS]
    if scanned and options.tesseract:
        for i, content in _ocr_pages(path, scanned, options.tesseract).items():
            if len(content.strip()) > len(texts[i].strip()):
                texts[i] = content
    elif not any(content.strip() for content in texts):
        raise ParseError("This PDF is a scan. Reading it needs Tesseract OCR installed.")
    return [Page(content, number) for number, content in enumerate(texts, start=1)]


def _ocr_pages(path: Path, indexes: list[int], tesseract: str) -> dict[int, str]:
    import pypdfium2
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = tesseract
    results = {}
    pdf = pypdfium2.PdfDocument(path)
    try:
        for i in indexes:
            try:
                image = pdf[i].render(scale=200 / 72).to_pil()
                results[i] = pytesseract.image_to_string(image, timeout=60)
            except (pytesseract.TesseractError, RuntimeError):
                logger.warning("OCR failed on page %d of %s", i + 1, path.name, exc_info=True)
    finally:
        pdf.close()
    return results


@parser(".docx")
def parse_docx(path: Path, options: ParseOptions) -> list[Page]:
    import docx
    from docx.table import Table

    try:
        document = docx.Document(str(path))
    except Exception as error:  # python-docx leaks zip, XML and key errors for bad files
        raise ParseError("This Word document is damaged and could not be read.") from error

    blocks = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            blocks += [" | ".join(cell.text.strip() for cell in row.cells) for row in item.rows]
        elif item.text.strip():
            level = _heading_level(item)
            blocks.append(f"{'#' * level} {item.text.strip()}" if level else item.text)
    return [Page("\n\n".join(block for block in blocks if block.strip()), headings=True)]


def _heading_level(paragraph) -> int:
    style = (paragraph.style.name if paragraph.style else "") or ""
    if style == "Title":
        return 1
    number = style.removeprefix("Heading ")
    return min(int(number), 6) if style.startswith("Heading ") and number.isdigit() else 0


@parser(".txt", ".md")
def parse_text(path: Path, options: ParseOptions) -> list[Page]:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return [Page(data.decode(encoding), headings=path.suffix.lower() == ".md")]
        except UnicodeDecodeError:
            continue
    raise ParseError("This file is not readable text.")
