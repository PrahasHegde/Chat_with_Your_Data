"""Chats as files to keep: Markdown and Word."""

import io
import re

from app.db import Message
from app.schemas import Source

# [1], [1, 2] and the 【1】 or 【1†source】 form that some models prefer.
CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]|【\s*\d+[^】]*】")
# Characters that XML, and so Word, cannot contain.
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MAX_TABLE_ROWS = 100
MAX_EXCERPT_CHARS = 300


def _numbers(citation: str) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", citation.split("†")[0])]


def _cited(message: Message) -> dict[int, Source]:
    numbers = {n for found in CITATION.findall(message.content) for n in _numbers(found)}
    sources = {source["index"]: Source(**source) for source in message.sources}
    return {n: sources[n] for n in sorted(numbers & sources.keys())}


def _label(source: Source) -> str:
    return f"{source.document_name}, page {source.page}" if source.page else source.document_name


def to_markdown(title: str, messages: list[Message]) -> str:
    parts = [f"# {title}"]
    for number, message in enumerate(messages):
        if message.role == "user":
            parts.append(f"## {' '.join(message.content.split())}")
            continue
        known = {source["index"] for source in message.sources}

        def footnotes(match: re.Match, number: int = number, known: set = known) -> str:
            indexes = _numbers(match.group())
            if not all(n in known for n in indexes):
                return match.group()
            return "".join(f"[^{number}-{n}]" for n in indexes)

        parts.append(CITATION.sub(footnotes, message.content))
        for index, source in _cited(message).items():
            body = f"`{' '.join(source.query.sql.split())}`" if source.query else source.text
            parts.append(f"[^{number}-{index}]: {_label(source)}: {' '.join(body.split())}")
    return "\n\n".join(parts) + "\n"


def to_word(title: str, messages: list[Message]) -> bytes:
    from docx import Document
    from docx.shared import Pt

    document = Document()
    document.styles["Normal"].font.name = "Calibri"
    document.styles["Normal"].font.size = Pt(11)
    document.core_properties.title = CONTROL.sub("", title)
    if sum(message.role == "user" for message in messages) > 1:
        document.add_heading(CONTROL.sub("", title), 0)
    for message in messages:
        if message.role == "user":
            question = CONTROL.sub("", " ".join(message.content.split()))
            document.add_heading(question, 1)
            continue
        _add_markdown(document, _plain_citations(message.content))
        for source in message.sources:
            if query := Source(**source).query:
                _add_table(
                    document,
                    [column.name for column in query.columns],
                    [["" if v is None else _figure(v) for v in row] for row in query.rows],
                )
        cited = _cited(message)
        if cited:
            document.add_heading("Sources", 3)
        for index, source in cited.items():
            paragraph = document.add_paragraph()
            paragraph.add_run(f"[{index}] {CONTROL.sub('', _label(source))}").bold = True
            excerpt = "calculated from every row" if source.query else " ".join(source.text.split())
            if len(excerpt) > MAX_EXCERPT_CHARS:
                excerpt = excerpt[:MAX_EXCERPT_CHARS].rstrip() + "…"
            paragraph.add_run(f"  {CONTROL.sub('', excerpt)}").font.size = Pt(9)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _plain_citations(content: str) -> str:
    return CITATION.sub(lambda m: "".join(f"[{n}]" for n in _numbers(m.group())), content)


def _figure(value) -> str:
    return f"{value:,.2f}" if isinstance(value, float) else str(value)


def _add_table(document, header: list, rows: list[list]) -> None:
    """Add a table. Cells are text, or inline Markdown tokens."""
    table = document.add_table(rows=0, cols=len(header))
    table.style = "Light Grid Accent 1"
    for row in [header, *rows[:MAX_TABLE_ROWS]]:
        for cell, content in zip(table.add_row().cells, row, strict=False):
            if isinstance(content, str):
                cell.text = CONTROL.sub("", content)
            else:
                _add_inline(cell.paragraphs[0], content)
    document.add_paragraph()


def _add_markdown(document, text: str) -> None:
    from markdown_it import MarkdownIt

    lists: list[str] = []  # the kinds of the lists we are inside, outermost first
    heading: str | None = None
    table: list[list] | None = None
    quoted = False
    for token in MarkdownIt("commonmark").enable("table").parse(CONTROL.sub("", text)):
        match token.type:
            case "bullet_list_open":
                lists.append("List Bullet")
            case "ordered_list_open":
                lists.append("List Number")
            case "bullet_list_close" | "ordered_list_close":
                lists.pop()
            case "heading_open":
                heading = f"Heading {min(int(token.tag[1]) + 1, 4)}"
            case "heading_close":
                heading = None
            case "blockquote_open" | "blockquote_close":
                quoted = token.nesting > 0
            case "table_open":
                table = []
            case "tr_open":
                table.append([])
            case "table_close":
                _add_table(document, table[0], table[1:])
                table = None
            case "inline" if table is not None:
                table[-1].append(token.children or [])
            case "inline":
                depth = min(len(lists), 3)
                item = f"{lists[-1]} {depth}" if depth > 1 else "".join(lists)
                style = heading or item or ("Intense Quote" if quoted else None)
                _add_inline(document.add_paragraph(style=style), token.children or [])
            case "fence" | "code_block":
                run = document.add_paragraph().add_run(token.content.rstrip())
                run.font.name = "Consolas"


def _add_inline(paragraph, tokens: list) -> None:
    bold = italic = 0
    for token in tokens:
        match token.type:
            case "strong_open" | "strong_close":
                bold += token.nesting
            case "em_open" | "em_close":
                italic += token.nesting
            case "softbreak":
                paragraph.add_run(" ")
            case "hardbreak":
                paragraph.add_run().add_break()
            case "text" | "code_inline" | "html_inline":
                run = paragraph.add_run(token.content)
                run.bold, run.italic = bold > 0 or None, italic > 0 or None
                if token.type == "code_inline":
                    run.font.name = "Consolas"
