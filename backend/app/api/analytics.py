import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from app.api.deps import AnalystDep, DocumentsDep, SettingsDep
from app.errors import AppError
from app.schemas import Analysis, AnalysisRequest, InsightsRequest

router = APIRouter(prefix="/documents/{document_id}", tags=["analytics"])


@router.post("/analysis", response_model=Analysis)
def analyse(document_id: str, body: AnalysisRequest, documents: DocumentsDep, analyst: AnalystDep):
    """Totals, trends and breakdowns of one table in a spreadsheet."""
    return analyst.analyse(documents.get(document_id).id, body)


@router.post("/insights")
async def insights(
    document_id: str,
    body: InsightsRequest,
    documents: DocumentsDep,
    analyst: AnalystDep,
    settings: SettingsDep,
):
    """A model's reading of the same figures. Server-sent events: token*, then end or error."""
    model = body.model or settings.llm_models[0]
    if model not in settings.llm_models:
        raise AppError(f"{model} is not an available model.")
    document = await run_in_threadpool(documents.get, document_id)
    facts = await run_in_threadpool(analyst.facts, document.id, document.name, body)

    def event(name: str, data) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    async def events() -> AsyncIterator[str]:
        switched: list[str] = []
        try:
            async for token in analyst.insights(facts, model, switched.append):
                if switched:
                    yield event("notice", {"model": switched.pop()})
                yield event("token", token)
            yield event("end", None)
        except AppError as error:
            yield event("error", error.message)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
