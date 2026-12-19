"""Split documents into passages that still make sense when read on their own."""

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.parsers import Page

# Change this when passages are built differently, so that stored documents are indexed again.
VERSION = 2

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


class Chunker:
    def __init__(self, size: int, overlap: int):
        self.size = size
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)

    def split(self, page: Page) -> list[str]:
        text = page.text.replace("\x00", "")
        return self._split_sections(text) if page.headings else self._splitter.split_text(text)

    def _split_sections(self, text: str) -> list[str]:
        """Keep sections whole where they fit, and start every passage with where it is from."""
        chunks: list[str] = []
        current = ""
        for path, body in sections(text):
            title = " › ".join(path)
            block = f"{title}\n{body}".strip()
            if current and len(current) + len(block) + 2 <= self.size:
                current += f"\n\n{block}"
                continue
            if current:
                chunks.append(current)
            if len(block) <= self.size:
                current = block
            else:
                current = ""
                chunks += [f"{title}\n{piece}".strip() for piece in self._splitter.split_text(body)]
        return [*chunks, current] if current else chunks


def sections(text: str) -> list[tuple[list[str], str]]:
    """Return each section's headings, outermost first, and the text directly under them."""
    found: list[tuple[list[str], str]] = []
    path: list[tuple[int, str]] = []
    lines: list[str] = []
    fenced = False

    def close() -> None:
        if body := "\n".join(lines).strip():
            found.append(([title for _, title in path], body))
        lines.clear()

    for line in text.splitlines():
        fenced ^= line.lstrip().startswith("```")
        heading = None if fenced else HEADING.match(line)
        if heading is None:
            lines.append(line)
            continue
        close()
        level = len(heading.group(1))
        path = [(depth, title) for depth, title in path if depth < level]
        path.append((level, heading.group(2)))
    close()
    return found
