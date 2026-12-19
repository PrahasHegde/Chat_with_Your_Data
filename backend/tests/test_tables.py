import io
from datetime import datetime

import openpyxl
import pytest

from app.services.chat import extract_sql
from app.services.storage import LocalFiles
from app.services.tables import QueryError, TableStore
from tests.test_chat import ask, events

CSV = b"Region,Sold on,Amount\nNorth,2024-01-05,10.5\nSouth,2024-01-09,20\nNorth,2024-02-01,30\n"


def workbook(**sheets):
    book = openpyxl.Workbook()
    book.remove(book.active)
    for title, rows in sheets.items():
        sheet = book.create_sheet(title)
        for row in rows:
            sheet.append(row)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path):
    return TableStore(LocalFiles(tmp_path / "data"))


def add(store, tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    described = store.build(name, path, path.suffix, name)
    return described


def test_csv_is_typed_described_and_queried(store, tmp_path):
    [description] = add(store, tmp_path, "Sales 2024.csv", CSV)
    assert "3 rows" in description
    assert '"Region" VARCHAR: one of North, South' in description
    with store.open([("Sales 2024.csv", "Sales 2024.csv")]) as tables:
        result = tables.run(
            'SELECT "Region", max("Sold on") AS latest, sum("Amount") AS total '
            "FROM sales_2024 GROUP BY 1 ORDER BY 3 DESC"
        )
    assert [c.type for c in result.columns] == ["text", "date", "number"]
    assert result.rows == [["North", "2024-02-01", 40.5], ["South", "2024-01-09", 20.0]]


def test_excel_with_title_blank_rows_and_mixed_cells(store, tmp_path):
    content = workbook(
        Orders=[
            ["Quarterly report"],
            [],
            ["Item", "Qty", "Code", "Due", "Qty"],
            ["Bolt", 3, "A1", datetime(2024, 3, 1), 1],
            ["Nut", None, 7, datetime(2024, 4, 1), 2],
        ],
        Empty=[],
        Staff=[["Name"], ["Priya"]],
    )
    assert len(add(store, tmp_path, "book.xlsx", content)) == 2
    orders, staff = store.preview("book.xlsx")
    assert (orders.name, staff.name) == ("book_orders", "book_staff")
    assert [(c.name, c.type) for c in orders.columns] == [
        ("Item", "text"),
        ("Qty", "number"),
        ("Code", "text"),
        ("Due", "date"),
        ("Qty_2", "number"),
    ]
    assert orders.rows == [["Bolt", 3, "A1", "2024-03-01", 1], ["Nut", None, "7", "2024-04-01", 2]]


@pytest.mark.parametrize("encoding", ["cp1252", "utf-16", "utf-8-sig"])
def test_encoded_csv_and_same_names_across_files(store, tmp_path, encoding):
    add(store, tmp_path, "data.csv", "Stadt;Wert\nKöln;1\nBonn;2\n".encode(encoding))
    add(store, tmp_path, "Data.xlsx", workbook(A=[["x"], [1]]))
    with store.open([("data.csv", "data.csv"), ("Data.xlsx", "Data.xlsx")]) as tables:
        assert [t.name for t in tables.tables] == ["data", "data_2"]
        assert tables.run("SELECT * FROM data ORDER BY Wert").rows[0] == ["Köln", 1]


def test_queries_are_confined(store, tmp_path):
    add(store, tmp_path, "data.csv", CSV)
    secret = (tmp_path / "data.csv").as_posix()
    with store.open([("data.csv", "data.csv")]) as tables:
        for sql in (
            f"SELECT * FROM read_csv('{secret}')",
            f"SELECT * FROM read_text('{secret}')",
            f"SELECT * FROM '{secret}'",
            "SELECT * FROM 'https://example.com/a.csv'",
            "DROP VIEW data",
            "DELETE FROM file0.main.data",
            f"COPY data TO '{secret}.out'",
            "SET enable_external_access = true",
            "SELECT 1; SELECT 2",
            "nonsense",
        ):
            with pytest.raises(QueryError):
                tables.run(sql)
        assert len(tables.run("SELECT * FROM data").rows) == 3


def test_slow_and_large_queries_are_bounded(store, tmp_path, monkeypatch):
    add(store, tmp_path, "data.csv", CSV)
    with store.open([("data.csv", "data.csv")]) as tables:
        result = tables.run("SELECT * FROM range(1000)")
        assert (len(result.rows), result.truncated) == (500, True)
        monkeypatch.setattr("app.services.tables.TIMEOUT_SECONDS", 0.3)
        with pytest.raises(QueryError, match="too long"):
            tables.run(
                "SELECT count(*) FROM range(10000000) a, range(10000000) b WHERE a.range > b.range"
            )


@pytest.mark.parametrize(
    ("reply", "sql"),
    [
        ("Sure:\n```sql\nSELECT 1\n```", "SELECT 1"),
        ("WITH a AS (SELECT 1) SELECT * FROM a", "WITH a AS (SELECT 1) SELECT * FROM a"),
        ("NONE", None),
        ("```\nNONE\n```", None),
    ],
)
def test_extract_sql(reply, sql):
    assert extract_sql(reply) == sql


@pytest.fixture
def conversation(client):
    return client.post("/api/conversations", json={}).json()["id"]


def script(client, *replies):
    from tests.fakes import ScriptedLLM

    client.app.state.chat.llm = llm = ScriptedLLM(*replies)
    return llm


def test_question_is_answered_from_a_corrected_query(client, upload, conversation):
    document = upload("sales.csv", CSV)
    assert document["status"] == "ready", document
    llm = script(
        client,
        '```sql\nSELECT sum("Amnt") FROM sales\n```',
        '```sql\nSELECT sum("Amount") AS total FROM sales\n```',
        "The total is 60.5 [1].",
    )
    result = events(ask(client, conversation, "What is the total?"))
    source = dict(result)["sources"][0]
    assert source["query"]["rows"] == [[60.5]]
    assert source["document_id"] == document["id"]
    assert "That failed" in llm.calls[1][0][-1].content
    assert "[1] sales.csv (calculation)\ntotal\n60.5" in llm.calls[2][0][-1].content
    assert result[-1][1]["sources"][0]["query"]["sql"].startswith("SELECT")


def test_failed_calculation_is_admitted_not_guessed(client, upload, conversation):
    upload("sales.csv", CSV)
    llm = script(client, "SELECT nope", "SELECT nope", "It could not be computed.")
    sources = dict(events(ask(client, conversation, "Total?")))["sources"]
    assert all(source["query"] is None for source in sources)
    assert "could not be computed" in llm.calls[2][0][-1].content


def test_calculations_are_skipped_when_not_needed(client, upload, conversation):
    upload("sales.csv", CSV)
    llm = script(client, "It lists sales [1].")
    llm.plan = '{"kind": "lookup", "searches": ["sales"], "spreadsheets": false}'
    result = events(ask(client, conversation, "What is this file?"))
    assert result[0] == ("status", {"stage": "searching", "searches": ["sales"]})
    assert len(llm.calls) == 1


def test_text_only_chats_skip_planning(client, upload, conversation, llm):
    upload()
    events(ask(client, conversation))
    assert len(llm.calls) == 1


def test_preview_and_delete(client, upload):
    document = upload("sales.csv", CSV)
    url = f"/api/documents/{document['id']}"
    [table] = client.get(f"{url}/tables").json()
    assert (table["name"], table["row_count"], len(table["rows"])) == ("sales", 3, 3)
    client.delete(url)
    assert client.app.state.documents.files.fetch(f"tables/{document['id']}.duckdb") is None


def test_bad_spreadsheets_explain_themselves(upload):
    assert "damaged" in upload("a.xlsx", b"nope")["error"]
    assert "No table" in upload("b.xlsx", workbook(A=[]))["error"]


def test_search_finds_titles_and_messages(client, upload, conversation):
    upload()
    events(ask(client, conversation, "100% sure?"))

    def search(q):
        return len(client.get("/api/conversations", params={"q": q}).json())

    assert [search(q) for q in ("SURE", "answer is 42", "100%", "1%s", "zebra")] == [1, 1, 1, 0, 0]


def test_export(client, upload, conversation):
    upload()
    events(ask(client, conversation, "Code: what/why?"))
    response = client.get(f"/api/conversations/{conversation}/export")
    assert "filename*=UTF-8''Code%20what%20why.md" in response.headers["content-disposition"]
    assert response.text == (
        "# Code: what/why?\n\n## Code: what/why?\n\nThe answer is 42 [^1-1].\n\n"
        "[^1-1]: notes.txt: The launch code is 42.\n"
    )
