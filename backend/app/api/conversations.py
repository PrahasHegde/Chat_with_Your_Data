import json
import re
from collections.abc import AsyncIterator
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, Response
from fastapi.responses import StreamingResponse

from app.api.deps import ChatDep
from app.schemas import (
    ConversationCreate,
    ConversationDetail,
    ConversationOut,
    ConversationUpdate,
    MessageCreate,
    RegenerateRequest,
)
from app.services.chat import ChatService, Turn

router = APIRouter(prefix="/conversations", tags=["conversations"])

EXPORT_TYPES = {
    "md": "text/markdown; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@router.get("", response_model=list[ConversationOut])
def list_conversations(chat: ChatDep, q: str = ""):
    """List chats, newest first. `q` keeps those whose title or messages contain it."""
    return chat.list_all(q.strip())


@router.post("", response_model=ConversationOut, status_code=201)
def create_conversation(body: ConversationCreate, chat: ChatDep):
    return chat.create(body.document_ids)


@router.get("/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, chat: ChatDep):
    return chat.get(conversation_id)


@router.get("/{conversation_id}/export")
def export_conversation(
    conversation_id: str,
    chat: ChatDep,
    format: Literal["md", "docx"] = "md",
    message: int | None = None,
):
    """Download a chat, or one answer in it, with its sources."""
    title, content = chat.export(conversation_id, format, message)
    filename = quote(re.sub(r'[\s\\/:*?"<>|\x00-\x1f]+', " ", title).strip(" .") or "chat")
    return Response(
        content,
        media_type=EXPORT_TYPES[format],
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}.{format}"},
    )


@router.patch("/{conversation_id}", response_model=ConversationOut)
def update_conversation(conversation_id: str, body: ConversationUpdate, chat: ChatDep):
    changes = body.model_dump(exclude_unset=True)
    if changes.get("title", "") is None:
        del changes["title"]
    return chat.update(conversation_id, changes)


@router.delete("/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, chat: ChatDep):
    chat.delete(conversation_id)


@router.post("/{conversation_id}/messages")
def send_message(conversation_id: str, body: MessageCreate, chat: ChatDep):
    """Ask a question. Answers with server-sent events: sources, token*, then done or error."""
    return _stream(chat, chat.ask(conversation_id, body.content, body.model))


@router.post("/{conversation_id}/regenerate")
def regenerate(conversation_id: str, body: RegenerateRequest, chat: ChatDep):
    """Answer the last question again, with the same event stream as sending a message."""
    return _stream(chat, chat.regenerate(conversation_id, body.model))


def _stream(chat: ChatService, turn: Turn) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        async for event in chat.answer(turn):
            yield f"event: {event.name}\ndata: {json.dumps(event.data)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
