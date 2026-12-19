import io

import docx
import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

from app.errors import ParseError
from app.main import create_app
from app.services import parsers
from tests.fakes import HashEmbedder, wait_for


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
    assert list(client.app.state.documents.upload_dir.iterdir()) == []
    assert client.get("/api/documents").json() == []


def test_same_content_is_stored_once(client, upload):
    first = upload("a.txt", b"identical")
    response = client.post("/api/documents", files={"file": ("b.txt", b"identical")})
    assert response.status_code == 200
    assert response.json()["id"] == first["id"]
    assert len(list(client.app.state.documents.upload_dir.iterdir())) == 1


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
    assert len(list(client.app.state.documents.upload_dir.iterdir())) == 1
    assert client.delete(f"/api/documents/{document['id']}").status_code == 404


def test_library_survives_restart_and_model_change(settings, llm):
    settings.full_context_chars = 0
    with TestClient(create_app(settings, HashEmbedder(), llm)) as client:
        document = client.post("/api/documents", files={"file": ("a.txt", b"zebra")}).json()
        wait_for(client, document["id"])

    with TestClient(create_app(settings, HashEmbedder(), llm)) as client:
        assert client.get("/api/documents").json()[0]["status"] == "ready"
        index = client.app.state.documents.index
        assert index.search(HashEmbedder().embed(["zebra"])[0], [1], 5) == [1]

    with TestClient(create_app(settings, HashEmbedder("other"), llm)) as client:
        assert wait_for(client, document["id"])["status"] == "ready"
        assert client.app.state.documents.get(document["id"]).embedding_model == "other"
