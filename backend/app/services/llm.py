"""Access to the language models, independent of who hosts them."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Protocol

from langchain_core.messages import BaseMessage

from app.config import Settings
from app.errors import LLMError

logger = logging.getLogger(__name__)

# Waiting this long for the chosen model beats answering with another one.
PATIENCE_SECONDS = 3
# How long to wait in total when every model is at its limit.
MAX_WAIT_SECONDS = 20


class LLM(Protocol):
    def stream(
        self,
        messages: list[BaseMessage],
        model: str,
        on_switch: Callable[[str], None] | None = None,
    ) -> AsyncIterator[str]:
        """Yield the reply as it is generated, raising `LLMError` on failure.

        `on_switch` is told if a model other than the requested one has to answer.
        """


def _split(model: str) -> tuple[str, str]:
    """Split a variant such as "openai/gpt-oss-120b:high" into the model and its effort."""
    name, _, effort = model.rpartition(":")
    return (name, effort) if effort in ("low", "medium", "high") and name else (model, "")


def _base(model: str) -> str:
    return _split(model)[0]


class LangChainLLM:
    """Uses another configured model when one is at its rate limit or unavailable.

    Providers limit each model separately, so switching is usually quicker than waiting.
    """

    def __init__(self, settings: Settings):
        self.provider = settings.llm_provider
        self.temperature = settings.llm_temperature
        self.models = settings.llm_models
        self._clients = {}
        self._blocked_until: dict[str, float] = {}

    def _client(self, model: str):
        if model not in self._clients:
            from langchain.chat_models import init_chat_model

            name, effort = _split(model)
            options = {"temperature": self.temperature, "max_retries": 0, "timeout": 60}
            if self.provider == "groq" and "gpt-oss" in model:
                # The last model only prepares searches, where speed matters more.
                helper = model == self.models[-1]
                options["reasoning_effort"] = effort or ("low" if helper else "medium")
            self._clients[model] = init_chat_model(name, model_provider=self.provider, **options)
        return self._clients[model]

    def _candidates(self, model: str) -> list[str]:
        """The requested model first, then the others, nearest in the configured order."""
        position = self.models.index(model) if model in self.models else 0
        # Variants share the limit of their model, so they cannot stand in for it.
        others = [m for m in self.models if _base(m) == m != _base(model)]
        return [model, *sorted(others, key=lambda m: abs(self.models.index(m) - position))]

    async def stream(
        self,
        messages: list[BaseMessage],
        model: str,
        on_switch: Callable[[str], None] | None = None,
    ) -> AsyncIterator[str]:
        candidates = self._candidates(model)
        deadline = time.monotonic() + MAX_WAIT_SECONDS
        failure: LLMError | None = None
        empty = False
        while True:
            # The first is listed twice to give it another go after a short wait.
            for candidate in [model, *candidates]:
                wait = self._blocked_until.get(_base(candidate), 0) - time.monotonic()
                if wait > 0:
                    if candidate != model or wait > PATIENCE_SECONDS:
                        continue
                    await asyncio.sleep(wait)
                started = False
                try:
                    async for chunk in self._client(candidate).astream(messages):
                        if chunk.text:
                            if not started and candidate != model and on_switch:
                                on_switch(candidate)
                            started = True
                            yield str(chunk.text)
                    if started:
                        return
                    # Thinking counts towards the length limit and can use all of it.
                    logger.warning("%s returned an empty reply", candidate)
                    empty = True
                except Exception as error:
                    logger.warning("%s failed: %s", candidate, error)
                    problem = LLMError(self._explain(error, candidate))
                    if started or not self._try_another(error, candidate):
                        raise problem from error
                    if getattr(error, "status_code", None) != 429:
                        failure = problem

            if empty:
                raise LLMError("The model returned an empty answer. Try again.")
            wait = min(self._blocked_until.get(_base(c), 0) for c in candidates) - time.monotonic()
            wait = max(wait, 0)
            if time.monotonic() + wait > deadline:
                raise failure or LLMError(self._limit_message(wait))
            await asyncio.sleep(wait)

    def _try_another(self, error: Exception, model: str) -> bool:
        """Note how long to leave a model alone, if a different one might do better."""
        status = getattr(error, "status_code", None)
        if status in (401, 403) or (status is None and "api_key" in str(error).lower()):
            return False
        pause = 30.0
        if status == 429:
            headers = getattr(getattr(error, "response", None), "headers", {})
            try:
                pause = float(headers.get("retry-after", 10))
            except ValueError:
                pause = 10.0
        self._blocked_until[_base(model)] = time.monotonic() + max(pause, 0.5)
        return True

    def _limit_message(self, wait: float) -> str:
        provider = self.provider.capitalize()
        if wait > 90:
            when = f"about {round(wait / 60)} minutes"
        else:
            when = f"{max(5, round(wait))} seconds"
        return f"The {provider} plan's limit is used up for every model. Try again in {when}."

    def _explain(self, error: Exception, model: str) -> str:
        provider = self.provider.capitalize()
        status = getattr(error, "status_code", None)
        key = f"{self.provider.upper()}_API_KEY"
        if status in (401, 403):
            return f"{provider} rejected the API key. Set a valid {key} and restart."
        if status == 404:
            return f"{model} is not available from {provider}. Choose another model."
        if status == 413:
            return "The question and its sources are too long for this model."
        if status == 429:
            return f"{provider} is rate-limiting requests. Wait a moment and try again."
        if status is not None:
            return f"{provider} returned an error ({status}). Try again in a moment."
        if "api_key" in str(error).lower():
            return f"No API key is configured. Set {key} and restart."
        return f"{provider} could not be reached. Check your connection and try again."
