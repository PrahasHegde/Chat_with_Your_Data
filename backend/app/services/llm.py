"""Access to the language model, independent of who hosts it."""

import logging
from collections.abc import AsyncIterator
from typing import Protocol

from langchain_core.messages import BaseMessage

from app.config import Settings
from app.errors import LLMError

logger = logging.getLogger(__name__)


class LLM(Protocol):
    def stream(self, messages: list[BaseMessage], model: str) -> AsyncIterator[str]:
        """Yield the reply as it is generated, raising `LLMError` on failure."""


class LangChainLLM:
    def __init__(self, settings: Settings):
        self.provider = settings.llm_provider
        self.temperature = settings.llm_temperature
        self._clients = {}

    def _client(self, model: str):
        if model not in self._clients:
            from langchain.chat_models import init_chat_model

            options = {"temperature": self.temperature, "max_retries": 2, "timeout": 60}
            if self.provider == "groq" and "gpt-oss" in model:
                options["reasoning_effort"] = "low"  # grounded lookup needs little reasoning
            self._clients[model] = init_chat_model(model, model_provider=self.provider, **options)
        return self._clients[model]

    async def stream(self, messages: list[BaseMessage], model: str) -> AsyncIterator[str]:
        try:
            async for chunk in self._client(model).astream(messages):
                if chunk.text:
                    yield str(chunk.text)
        except Exception as error:
            logger.warning("%s request failed: %s", self.provider, error)
            raise LLMError(self._explain(error, model)) from error

    def _explain(self, error: Exception, model: str) -> str:
        provider = self.provider.capitalize()
        status = getattr(error, "status_code", None)
        key = f"{self.provider.upper()}_API_KEY"
        if status in (401, 403):
            return f"{provider} rejected the API key. Set a valid {key} in .env and restart."
        if status == 404:
            return f"{model} is not available from {provider}. Choose another model."
        if status == 413:
            return "The question and its sources are too long for this model."
        if status == 429:
            return f"{provider} is rate-limiting requests. Wait a moment and try again."
        if status is not None:
            return f"{provider} returned an error ({status}). Try again in a moment."
        if "api_key" in str(error).lower():
            return f"No API key is configured. Set {key} in .env and restart."
        return f"{provider} could not be reached. Check your connection and try again."
