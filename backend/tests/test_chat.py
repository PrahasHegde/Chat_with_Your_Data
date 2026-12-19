import asyncio
import json

import pytest

from app.errors import LLMError


@pytest.fixture
def conversation(client):
    return client.post("/api/conversations", json={}).json()["id"]


def events(response):
    assert response.status_code == 200, response.text
    blocks = [block.split("\n") for block in response.text.strip().split("\n\n")]
    return [(b[0].removeprefix("event: "), json.loads(b[1].removeprefix("data: "))) for b in blocks]


def ask(client, conversation, content="What is the launch code?", **body):
    return client.post(
        f"/api/conversations/{conversation}/messages", json={"content": content, **body}
    )


def messages(client, conversation):
    return client.get(f"/api/conversations/{conversation}").json()["messages"]


def test_answer_streams_and_is_saved_with_sources(client, upload, conversation, llm):
    upload()
    result = events(ask(client, conversation))
    assert [name for name, _ in result] == ["sources", "token", "token", "done"]
    assert result[0][1][0]["document_name"] == "notes.txt"

    question, answer = messages(client, conversation)
    assert question["content"] == "What is the launch code?"
    assert answer == result[-1][1]
    assert answer["content"] == "The answer is 42 [1]."
    assert client.get("/api/conversations").json()[0]["title"] == "What is the launch code?"

    prompt, model = llm.calls[0]
    assert model == "big"
    assert "[1] notes.txt\nThe launch code is 42." in prompt[-1].content


def test_follow_up_is_rewritten_with_history_on_the_small_model(client, upload, conversation, llm):
    upload()
    events(ask(client, conversation))
    events(ask(client, conversation, "Why?"))
    assert [model for _, model in llm.calls] == ["big", "small", "big"]
    assert [m.type for m in llm.calls[2][0]] == ["system", "human", "ai", "human"]


def test_needs_a_ready_document(client, conversation):
    assert ask(client, conversation).status_code == 409
    assert messages(client, conversation) == []


def test_scope_limits_sources_and_never_widens(client, upload, conversation):
    chosen = upload("chosen.txt", b"alpha")
    upload("other.txt", b"beta")
    url = f"/api/conversations/{conversation}"
    client.patch(url, json={"document_ids": [chosen["id"]]})
    sources = events(ask(client, conversation))[0][1]
    assert [s["document_name"] for s in sources] == ["chosen.txt"]

    client.delete(f"/api/documents/{chosen['id']}")
    assert client.get(url).json()["document_ids"] == []
    assert ask(client, conversation).status_code == 409


def test_failure_keeps_partial_answer_and_can_be_regenerated(client, upload, conversation, llm):
    upload()
    llm.error = LLMError("Rate limited")
    assert events(ask(client, conversation))[-1] == ("error", "Rate limited")
    assert len(messages(client, conversation)) == 2

    llm.error, llm.reply = None, ["Better [1]"]
    events(client.post(f"/api/conversations/{conversation}/regenerate", json={}))
    assert [m["content"] for m in messages(client, conversation)] == [
        "What is the launch code?",
        "Better [1]",
    ]


def test_stopping_saves_what_was_generated(client, upload, conversation):
    upload()
    chat = client.app.state.chat

    async def read_one_token_then_leave():
        stream = chat.answer(chat.ask(conversation, "Code?", None))
        async for event in stream:
            if event.name == "token":
                break
        await stream.aclose()

    asyncio.run(read_one_token_then_leave())
    assert messages(client, conversation)[-1]["content"] == "The answer"


def test_hybrid_search_finds_exact_terms(client, upload, settings):
    settings.full_context_chars = 0
    for i in range(30):
        upload(f"{i}.txt", f"Part number AX-{i:03} costs {i} euros".encode())
    sources = client.app.state.chat.retriever.retrieve('How much is "AX-017"? (NOT sure)', None)
    assert "AX-017" in sources[0].text
    assert len(sources) == settings.retrieval_k


def test_validation_and_missing(client, conversation, upload):
    upload()
    assert ask(client, conversation, "   ").status_code == 422
    assert ask(client, conversation, model="nope").status_code == 400
    assert ask(client, "missing").status_code == 404
    assert client.delete(f"/api/conversations/{conversation}").status_code == 204
    assert client.get(f"/api/conversations/{conversation}").status_code == 404


def test_foreign_host_is_refused(client):
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_failed_regeneration_keeps_the_old_answer(client, upload, conversation, llm):
    upload()
    events(ask(client, conversation))
    llm.error = LLMError("Rate limited")
    events(client.post(f"/api/conversations/{conversation}/regenerate", json={}))
    assert [m["content"] for m in messages(client, conversation)] == [
        "What is the launch code?",
        "The answer is 42 [1].",
    ]


def test_history_drops_old_citations(client, upload, conversation, llm):
    upload()
    events(ask(client, conversation))
    events(ask(client, conversation, "Why?"))
    assert llm.calls[-1][0][2].content == "The answer is 42 ."
