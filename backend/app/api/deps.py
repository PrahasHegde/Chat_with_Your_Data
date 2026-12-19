from typing import Annotated

from fastapi import Depends, Request

from app.config import Settings
from app.services.analytics import Analyst
from app.services.chat import ChatService
from app.services.documents import DocumentService


def settings(request: Request) -> Settings:
    return request.app.state.settings


def documents(request: Request) -> DocumentService:
    return request.app.state.documents


def chat(request: Request) -> ChatService:
    return request.app.state.chat


def analyst(request: Request) -> Analyst:
    return request.app.state.analyst


SettingsDep = Annotated[Settings, Depends(settings)]
DocumentsDep = Annotated[DocumentService, Depends(documents)]
ChatDep = Annotated[ChatService, Depends(chat)]
AnalystDep = Annotated[Analyst, Depends(analyst)]
