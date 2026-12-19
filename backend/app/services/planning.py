"""Work out what a question needs before searching: which passages, documents and spreadsheets."""

import json
import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.errors import LLMError
from app.services.llm import LLM

logger = logging.getLogger(__name__)

MAX_SEARCHES = 4
MAX_LISTED_DOCUMENTS = 50

PROMPT = """\
You prepare the search behind a document assistant. Read the user's last message in the light of \
the conversation and reply with one JSON object, nothing else:

{{"kind": "...", "searches": ["..."], "documents": [], "spreadsheets": false}}

- kind: "overview" if answering means reading whole documents (summarise, main points, what is \
this about, list all topics); "chat" if it needs no documents at all (greetings, thanks, \
what can you do); otherwise "lookup".
- searches: for a lookup, 1 to {limit} short searches that together find everything a complete \
answer needs. Resolve words like "it" or "there" from the conversation. Use a separate search for \
each part, person, place or item. Use the words the documents probably use, not only the user's, \
and the general rule as well as the specific case: for "can my golden retriever come to room \
12" use "pets policy dogs" and "room 12 rules".
- Write the searches in the language of the documents below, judging by their names and opening \
words. Translate them if the user writes in another language.
- documents: the numbers of the documents the user names or clearly means, even loosely ("the \
contract"); [] if it could be any.
- spreadsheets: true if figures from a spreadsheet could help, such as totals, rankings, trends or \
the reasons behind them.

Documents:
{documents}"""


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    name: str
    opening: str


@dataclass(frozen=True)
class Plan:
    kind: Literal["lookup", "overview", "chat"] = "lookup"
    searches: list[str] = field(default_factory=list)
    document_ids: list[str] = field(default_factory=list)
    spreadsheets: bool = True


async def make_plan(
    llm: LLM,
    model: str,
    question: str,
    history: list[BaseMessage],
    documents: list[DocumentInfo],
) -> Plan:
    """Ask a small model for a plan. Without a usable one, search for the question as it is."""
    listed = documents[:MAX_LISTED_DOCUMENTS]
    lines = [f"{n}. {d.name}: {d.opening}" for n, d in enumerate(listed, start=1)]
    messages = [
        SystemMessage(PROMPT.format(limit=MAX_SEARCHES, documents="\n".join(lines))),
        *history,
        HumanMessage(f"Prepare the search for this message: {question}"),
    ]
    try:
        reply = "".join([token async for token in llm.stream(messages, model)])
    except LLMError as error:
        logger.warning("Planning failed: %s", error.message)
        reply = ""
    plan = parse_plan(reply, question, [d.id for d in listed])
    named = [d.id for d in documents if Path(d.name).stem.lower() in question.lower()]
    return replace(plan, document_ids=list(dict.fromkeys(named + plan.document_ids)))


def parse_plan(reply: str, question: str, document_ids: list[str]) -> Plan:
    found = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(found.group()) if found else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        return Plan(searches=[question])

    def items(name: str, kind: type) -> list:
        value = data.get(name)
        return [i for i in value if type(i) is kind] if isinstance(value, list) else []

    searches = [s.strip()[:300] for s in items("searches", str) if s.strip()][:MAX_SEARCHES]
    kind = data.get("kind")
    return Plan(
        kind=kind if kind in ("overview", "chat") else "lookup",
        searches=searches or [question],
        document_ids=[
            document_ids[n - 1] for n in items("documents", int) if 0 < n <= len(document_ids)
        ],
        spreadsheets=data.get("spreadsheets") is True,
    )
