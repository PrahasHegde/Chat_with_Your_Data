import io
import shutil
from datetime import timedelta

import docx
import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas
from sqlalchemy import select

from app.db import FilePart, IndexingJob, new_id, now
from app.errors import ParseError
from app.main import create_app
from app.services import parsers, storage
from app.services.storage import LocalFiles
from tests.fakes import HashEmbedder, wait_for


def stored_files(client):
    """Names of the uploads that are kept, wherever this configuration keeps them."""
    files = client.app.state.documents.files
    if isinstance(files, LocalFiles):
        return {p.name for p in files.root.glob("uploads/*")} | {
            p.name for p in files.root.glob("tmp/*")
        }
    with files.sessions() as session:
        return set(session.scalars(select(FilePart.key).where(FilePart.number == 0)))


def make_pdf(*pages):
    buffer = io.BytesIO()
    canvas = Canvas(buffer)
    for text in pages:
        canvas.drawString(72, 720, text)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def test_upload_indexes_pdf_with_one_based_pages(client, upload):
    document = upload("report.pdf", make_pdf("First page has some text", "Second page has more"))
    assert document["status"] == "ready"
    assert document["page_count"] == 2
    sources = client.app.state.chat.retriever.retrieve("second", None)
    assert [s.page for s in sources] == [1, 2]


def test_docx_keeps_paragraphs_and_tables_in_order(tmp_path):
    document = docx.Document()
    document.add_paragraph("Before")
    cells = document.add_table(rows=1, cols=2).rows[0].cells
    cells[0].text, cells[1].text = "Region", "Revenue"
    document.add_paragraph("After")
    document.save(tmp_path / "a.docx")
    [page] = parsers.parse(tmp_path / "a.docx", ".docx", parsers.ParseOptions())
    assert page.text == "Before\n\nRegion | Revenue\n\nAfter"


def test_scan_without_ocr_explains_itself(tmp_path):
    (tmp_path / "scan.pdf").write_bytes(make_pdf(""))
    with pytest.raises(ParseError, match="Tesseract"):
        parsers.parse(tmp_path / "scan.pdf", ".pdf", parsers.ParseOptions())


@pytest.mark.skipif(not parsers.find_tesseract(None), reason="Tesseract is not installed")
def test_scan_is_read_with_ocr(tmp_path):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1200, 400), "white")
    font = ImageFont.load_default(size=64)
    ImageDraw.Draw(image).text((60, 150), "Invoice total 1250 euros", "black", font)
    image.save(tmp_path / "scan.pdf")
    options = parsers.ParseOptions(tesseract=parsers.find_tesseract(None))
    [page] = parsers.parse(tmp_path / "scan.pdf", ".pdf", options)
    assert "1250" in page.text


def test_bad_files_fail_with_a_reason_and_can_be_retried(client, upload):
    document = upload("broken.pdf", b"not a pdf")
    assert document["status"] == "failed"
    assert "damaged" in document["error"]
    assert client.post(f"/api/documents/{document['id']}/retry").status_code == 200


def test_upload_rejections(client):
    def post(name, content):
        return client.post("/api/documents", files={"file": (name, content)})

    assert post("run.exe", b"x").status_code == 415
    assert post("empty.txt", b"").status_code == 422
    assert post("big.txt", b"x" * (1024 * 1024 + 1)).status_code == 413
    assert stored_files(client) == set()
    assert client.get("/api/documents").json() == []


def test_same_content_is_stored_once(client, upload):
    first = upload("a.txt", b"identical")
    response = client.post("/api/documents", files={"file": ("b.txt", b"identical")})
    assert response.status_code == 200
    assert response.json()["id"] == first["id"]
    assert len(stored_files(client)) == 1


def test_path_in_filename_is_ignored(upload):
    assert upload("..\\..\\evil/notes.txt")["name"] == "notes.txt"


def test_file_is_served_without_sniffing(client, upload):
    document = upload("page.md", b"<script>alert(1)</script>")
    response = client.get(f"/api/documents/{document['id']}/file")
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["x-content-type-options"] == "nosniff"


def test_delete_removes_file_chunks_and_search_entries(client, upload, settings):
    settings.full_context_chars = 0
    document = upload("gone.txt", b"zebra facts")
    upload("kept.txt", b"lion facts")
    assert client.delete(f"/api/documents/{document['id']}").status_code == 204
    sources = client.app.state.chat.retriever.retrieve("zebra facts", None)
    assert [s.document_name for s in sources] == ["kept.txt"]
    assert len(stored_files(client)) == 1
    assert client.delete(f"/api/documents/{document['id']}").status_code == 404


def test_library_survives_restart_and_model_change(settings, llm):
    settings.full_context_chars = 0
    with TestClient(create_app(settings, HashEmbedder(), llm)) as client:
        document = client.post("/api/documents", files={"file": ("a.txt", b"zebra")}).json()
        wait_for(client, document["id"])

    with TestClient(create_app(settings, HashEmbedder(), llm)) as client:
        assert client.get("/api/documents").json()[0]["status"] == "ready"
        [source] = client.app.state.chat.retriever.retrieve("zebra", None)
        assert source.text == "zebra"

    with TestClient(create_app(settings, HashEmbedder("other"), llm)) as client:
        if settings.serverless:  # nothing runs between requests, so it has to be asked for
            assert "model changed" in wait_for(client, document["id"])["error"]
            client.post(f"/api/documents/{document['id']}/retry")
        assert wait_for(client, document["id"])["status"] == "ready"
        assert client.app.state.documents.get(document["id"]).embedding_model == "other"


def send_parts(client, name, *parts, announced=None):
    upload_id = new_id()
    for number, part in enumerate(parts):
        response = client.put(f"/api/documents/parts/{upload_id}/{number}", content=part)
        assert response.status_code == 204
    body = {"name": name, "parts": announced or len(parts)}
    return client.post(f"/api/documents/parts/{upload_id}", json=body)


def test_large_files_can_be_sent_in_parts(client):
    response = send_parts(client, "long.txt", b"The launch ", b"code ", b"is 42.")
    assert response.status_code == 201
    document = wait_for(client, response.json()["id"])
    assert document["status"] == "ready"
    file = client.get(f"/api/documents/{document['id']}/file")
    assert file.content == b"The launch code is 42."
    assert send_parts(client, "copy.txt", b"The launch code is 42.").status_code == 200
    with client.app.state.documents.sessions() as session:
        partial = select(FilePart.key).where(FilePart.key.startswith("partial/"))
        assert session.scalars(partial).all() == []


def test_incomplete_or_oversized_parts_are_refused(client):
    assert send_parts(client, "a.txt", b"one", announced=2).status_code == 400
    assert send_parts(client, "b.txt", b"x" * 700_000, b"x" * 700_000).status_code == 413
    assert client.put("/api/documents/parts/not-an-id/0", content=b"x").status_code == 422
    assert client.get("/api/documents").json() == []


def test_interrupted_indexing_is_reported_when_serverless(client, upload, settings):
    settings.serverless = True
    document = upload()
    with client.app.state.documents.sessions() as session:
        client.app.state.documents._load(session, document["id"]).status = "processing"
        job = session.get(IndexingJob, document["id"])
        session.commit()
        assert client.get("/api/documents").json()[0]["status"] == "processing"
        job.started_at = now() - timedelta(minutes=10)
        session.commit()
    [listed] = client.get("/api/documents").json()
    assert listed["status"] == "failed"
    assert "too long" in listed["error"]


def test_files_survive_losing_the_local_cache(client, upload):
    files = client.app.state.documents.files
    if isinstance(files, LocalFiles):
        pytest.skip("needs Postgres")
    document = upload("sales.csv", b"Region,Amount\nNorth,10\n")
    shutil.rmtree(files.cache.root)
    file = client.get(f"/api/documents/{document['id']}/file")
    assert file.content == b"Region,Amount\nNorth,10\n"
    [table] = client.get(f"/api/documents/{document['id']}/tables").json()
    assert table["rows"] == [["North", 10]]


def test_spreadsheets_can_be_queried_together_with_a_full_cache(client, upload, monkeypatch):
    monkeypatch.setattr(storage, "CACHE_BYTES", 0)
    names = ("north", "south", "west")
    documents = [upload(f"{n}.csv", f"Region,Amount\n{n},10\n".encode()) for n in names]
    with client.app.state.documents.tables.open([(d["id"], d["name"]) for d in documents]) as db:
        total = "+".join(f'(SELECT sum("Amount") FROM {n})' for n in names)
        assert db.run(f"SELECT {total}").rows == [[30]]
