from fastapi import APIRouter, Response, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import DocumentsDep
from app.schemas import DocumentOut, TablePreview

router = APIRouter(prefix="/documents", tags=["documents"])

# Never text/html: uploaded files must not run as pages on this origin.
INLINE_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
}


@router.get("", response_model=list[DocumentOut])
def list_documents(documents: DocumentsDep):
    return documents.list_all()


@router.post("", response_model=DocumentOut, status_code=201)
def upload_document(file: UploadFile, documents: DocumentsDep, response: Response):
    """Upload one file. Returns 200 with the existing document if it is already in the library."""
    document, created = documents.upload(file.filename or "", file.file)
    if not created:
        response.status_code = 200
    return document


@router.post("/{document_id}/retry", response_model=DocumentOut)
def retry_document(document_id: str, documents: DocumentsDep):
    return documents.retry(document_id)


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
