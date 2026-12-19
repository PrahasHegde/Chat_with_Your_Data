import asyncio
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.errors import LLMError
from app.services.llm import LangChainLLM


class ProviderError(Exception):
    def __init__(self, status_code, retry_after="60"):
        super().__init__(f"status {status_code}")
        self.status_code = status_code
        self.response = SimpleNamespace(headers={"retry-after": retry_after})


class Client:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def astream(self, messages):
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        for part in outcome if isinstance(outcome, list) else [outcome]:
            if isinstance(part, Exception):
                raise part
            yield SimpleNamespace(text=part)


def make(**clients):
    llm = LangChainLLM(Settings(_env_file=None, llm_models=list(clients)))
    llm._clients = clients
    return llm


def run(llm, model):
    switched = []

    async def read():
        return "".join([token async for token in llm.stream([], model, switched.append)])

    return asyncio.run(read()), switched


def test_another_model_steps_in_at_the_limit_and_the_limit_is_remembered():
    big, small = Client(ProviderError(429)), Client("hello")
    llm = make(big=big, small=small)
    assert run(llm, "big") == ("hello", ["small"])
    assert run(llm, "big") == ("hello", ["small"])
    assert (big.calls, small.calls) == (1, 2)


def test_short_limits_are_waited_out():
    big = Client(ProviderError(429, "0.05"), "hello")
    assert run(make(big=big, small=Client(ProviderError(429))), "big") == ("hello", [])


def test_daily_limit_on_every_model_says_when_to_return():
    llm = make(big=Client(ProviderError(429, "900")), small=Client(ProviderError(429, "1200")))
    with pytest.raises(LLMError, match="15 minutes"):
        run(llm, "big")


def test_bad_keys_and_broken_answers_do_not_switch():
    small = Client("hello")
    with pytest.raises(LLMError, match="API key"):
        run(make(big=Client(ProviderError(401)), small=small), "big")
    with pytest.raises(LLMError):
        run(make(big=Client(["Half an ", ProviderError(500)]), small=small), "big")
    assert small.calls == 0


def test_an_empty_reply_is_tried_again_and_then_handed_over():
    big, small = Client([]), Client("hello")
    assert run(make(big=big, small=small), "big") == ("hello", ["small"])
    assert big.calls == 2

    big = Client([])
    with pytest.raises(LLMError, match="empty"):
        run(make(big=big, small=Client(ProviderError(429))), "big")
    assert big.calls == 2


def test_variants_share_a_limit_and_never_stand_in():
    settings = Settings(_env_file=None, llm_models=["big", "big:high", "llama:8b"])
    llm = LangChainLLM(settings)
    big, small = Client(ProviderError(429)), Client("hello")
    llm._clients = {"big": big, "big:high": Client("no"), "llama:8b": small}
    assert run(llm, "big") == ("hello", ["llama:8b"])
    assert run(llm, "big:high") == ("hello", ["llama:8b"])  # the same model is at its limit


def test_effort_of_a_variant_is_passed_on(monkeypatch):
    made = []
    monkeypatch.setattr(
        "langchain.chat_models.init_chat_model", lambda name, **k: made.append((name, k))
    )
    llm = LangChainLLM(Settings(_env_file=None, llm_models=["a/gpt-oss:high", "a/gpt-oss", "z"]))
    for model in llm.models:
        llm._client(model)
    assert [(name, k.get("reasoning_effort")) for name, k in made] == [
        ("a/gpt-oss", "high"),
        ("a/gpt-oss", "medium"),
        ("z", None),
    ]
