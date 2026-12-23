"""LLM providers behind a small interface, plus the fallback used without one."""

import logging
from typing import Protocol

import httpx2
from google import genai
from google.genai import errors, types

from docuquery.config import Settings
from docuquery.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

TIMEOUT_MS = 30_000
MAX_ATTEMPTS = 2  # one quick retry; after that a fallback answer beats a long wait


class LLMError(RuntimeError):
    """The LLM gave no answer; the message is safe to show to users."""


class RateLimitError(LLMError):
    """The provider's usage limit was reached."""


class UnavailableError(LLMError):
    """The provider is overloaded or unreachable, so trying again later may work."""


class LLM(Protocol):
    """Anything that can answer a prompt. Implement this to add Groq, OpenAI and so on."""

    @property
    def name(self) -> str: ...

    def generate(self, system: str, prompt: str) -> str:
        """Return the reply text, or raise ``LLMError``."""
        ...


class GeminiLLM:
    """Google Gemini through the official SDK."""

    def __init__(self, api_key: str, model: str, client: genai.Client | None = None) -> None:
        self._model = model
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=TIMEOUT_MS,
                # Use IPv4 only. The API lists several IPv6 addresses first, and on networks with
                # broken IPv6 the client waits out the full timeout on each, taking minutes.
                client_args={"transport": httpx2.HTTPTransport(local_address="0.0.0.0")},
                retry_options=types.HttpRetryOptions(attempts=MAX_ATTEMPTS),
            ),
        )

    @property
    def name(self) -> str:
        return self._model

    def generate(self, system: str, prompt: str) -> str:
        """Send one request to Gemini, turning every failure into an ``LLMError``."""
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system),
            )
            text = (response.text or "").strip()
        except errors.APIError as error:
            logger.warning("Gemini request failed: %s %s", error.code, error.status)
            raise self._explain(error) from error
        except Exception as error:  # timeouts and connection errors vary by HTTP library
            logger.warning("Gemini request failed: %s", type(error).__name__)
            raise UnavailableError("Gemini could not be reached.") from error
        if not text:
            raise LLMError("Gemini returned an empty answer.")
        return text

    def _explain(self, error: errors.APIError) -> LLMError:
        if error.code == 429:
            return RateLimitError("The Gemini usage limit was reached. Try again later.")
        if error.code in (401, 403) or "API key" in (error.message or ""):
            return LLMError("Gemini rejected the API key. Check GEMINI_API_KEY.")
        if error.code == 404:
            return LLMError(f"Gemini model '{self._model}' was not found. Check GEMINI_MODEL.")
        if error.code >= 500:
            return UnavailableError("Gemini is overloaded right now. Try again in a moment.")
        return LLMError(f"Gemini could not process the request (error {error.code}).")


def create_llm(settings: Settings) -> LLM | None:
    """Return the configured LLM, or ``None`` when no API key is set."""
    key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
    return GeminiLLM(key, settings.gemini_model) if key else None


def extractive_answer(retrieved: list[RetrievedChunk]) -> str:
    """Quote the retrieved passages with citations, for when no LLM is available."""
    quotes = [
        "> " + item.chunk.text.replace("\n", "\n> ") + f"\n\n{item.chunk.citation}"
        for item in retrieved
    ]
    return "\n\n".join(["These passages are the closest matches to your question:", *quotes])
