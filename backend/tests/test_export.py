import io

import pytest
from docx import Document

from tests.test_chat import ask, events, messages

ANSWER = """You get **28 days** [1].

### Details

- First point 【1†L1-L2】
  - Nested *point*
1. A step

| Office | Days |
|---|---|
| Leeds | **28** |

> **Keep in mind:** ask `early`.

```
code
```
"""


@pytest.fixture
def conversation(client, upload, llm):
    upload()
    id = client.post("/api/conversations", json={}).json()["id"]
    llm.reply = [ANSWER]
    events(ask(client, id, "How many days?\x0b"))
    llm.reply = ["Second [1]."]
    events(ask(client, id, "And then?"))
    return id


def test_whole_chat_as_word(client, conversation):
    response = client.get(f"/api/conversations/{conversation}/export?format=docx")
    assert response.headers["content-disposition"].endswith("How%20many%20days.docx")
    document = Document(io.BytesIO(response.content))
    found = {(p.style.name, p.text) for p in document.paragraphs}
    assert {
        ("Heading 1", "How many days?"),
        ("Normal", "You get 28 days [1]."),
        ("Heading 4", "Details"),
        ("List Bullet", "First point [1]"),
        ("List Bullet 2", "Nested point"),
        ("List Number", "A step"),
        ("Intense Quote", "Keep in mind: ask early."),
        ("Normal", "code"),
        ("Normal", "[1] notes.txt  The launch code is 42."),
        ("Heading 1", "And then?"),
    } <= found
    assert [[c.text for c in row.cells] for row in document.tables[0].rows] == [
        ["Office", "Days"],
        ["Leeds", "28"],
    ]


def test_single_answer(client, conversation):
    url = f"/api/conversations/{conversation}/export"
    answer = messages(client, conversation)[3]
    text = client.get(url, params={"message": answer["id"]}).text
    assert text.startswith("# And then?\n\n## And then?\n\nSecond [^1-1].")
    assert "28 days" not in text
    assert client.get(url, params={"message": 99999}).status_code == 404
    assert client.get(url, params={"format": "exe"}).status_code == 422
