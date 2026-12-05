"""LLM via OpenRouter (§2.2): fábrica do cliente compartilhado e protocolo LLMClient."""
from __future__ import annotations

import os
import random
import time
from typing import Protocol

from openai import APIStatusError, OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def make_openrouter_client() -> OpenAI:
    """Cliente OpenAI apontando para o OpenRouter (§2.2).

    A chave vem de OPENROUTER_API_KEY e nunca é gravada em disco.
    """
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=0,
    )


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict],
        *,
        model: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str: ...


class OpenRouterLLM:
    """chat.completions no OpenRouter com retry/backoff em 429/5xx (§2.2)."""

    def __init__(
        self,
        client: OpenAI | None = None,
        timeout: float = 60.0,
        max_attempts: int = 6,
    ):
        self.client = client or make_openrouter_client()
        self.timeout = timeout
        self.max_attempts = max_attempts

    def complete(
        self,
        messages: list[dict],
        *,
        model: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        kwargs: dict = {"model": model, "messages": messages, "temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        last_exc: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status == 429 or (status is not None and status >= 500):
                    last_exc = exc
                    time.sleep(min(2**attempt + random.random(), 60.0))
                    continue
                raise
        raise RuntimeError(f"LLM falhou após {self.max_attempts} tentativas") from last_exc
