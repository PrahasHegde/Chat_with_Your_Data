from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Path, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.api.deps import DocumentsDep
from app.errors import TooLarge
from app.schemas import DocumentOut, PartsUploaded, TablePreview

router = APIRouter(prefix="/documents", tags=["documents"])

UploadId = Annotated[str, Path(pattern="^[0-9a-f]{32}$")]
MAX_PART_BYTES = 8 * 1024 * 1024

# Never text/html: uploaded files must not run as pages on this origin.
INLINE_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
}


@router.get("", response_model=list[DocumentOut])
def list_documents(documents: DocumentsDep, background: BackgroundTasks):
    return documents.list_all(background.add_task)


@router.post("", response_model=DocumentOut, status_code=201)
def upload_document(
    file: UploadFile, documents: DocumentsDep, response: Response, background: BackgroundTasks
):
    """Upload one file. Returns 200 with the existing document if it is already in the library."""
    document, created = documents.upload(file.filename or "", file.file, background.add_task)
    if not created:
        response.status_code = 200
    return document


@router.put("/parts/{upload_id}/{number}", status_code=204)
async def upload_part(
    upload_id: UploadId,
    number: Annotated[int, Path(ge=0, lt=1000)],
    request: Request,
    documents: DocumentsDep,
):
    """Send one part of a file that is too large for a single request."""
    data = bytearray()
    async for block in request.stream():
        data += block
        if len(data) > MAX_PART_BYTES:
            raise TooLarge("This part is too large.")
    await run_in_threadpool(documents.partial.add, upload_id, number, bytes(data))


@router.post("/parts/{upload_id}", response_model=DocumentOut, status_code=201)
def finish_parts(
    upload_id: UploadId,
    body: PartsUploaded,
    documents: DocumentsDep,
    response: Response,
    background: BackgroundTasks,
):
    """Combine the parts of a file. Answers like uploading it in one request."""
    document, created = documents.upload_parts(
        upload_id, body.name, body.parts, background.add_task
    )
    if not created:
        response.status_code = 200
    return document


@router.post("/{document_id}/retry", response_model=DocumentOut)
def retry_document(document_id: str, documents: DocumentsDep, background: BackgroundTasks):
    return documents.retry(document_id, background.add_task)


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, documents: DocumentsDep):
    documents.delete(document_id)


@router.get("/{document_id}/tables", response_model=list[TablePreview])
def preview_tables(document_id: str, documents: DocumentsDep):
    """The first rows of each table in a spreadsheet; empty for other documents."""
    return documents.tables.preview(documents.get(document_id).id)


@router.get("/{document_id}/file")
def download_document(document_id: str, documents: DocumentsDep):
    document = documents.get(document_id)
    inline = document.extension in INLINE_TYPES
    return FileResponse(
        documents.path(document),
        filename=document.name,
        media_type=INLINE_TYPES.get(document.extension, "application/octet-stream"),
        content_disposition_type="inline" if inline else "attachment",
        headers={"X-Content-Type-Options": "nosniff"},
    )
