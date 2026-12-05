"""Embeddings via OpenRouter (§2.1): protocolo Embedder + OpenRouterEmbedder."""
from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path
from typing import Protocol

import numpy as np
from openai import APIStatusError, OpenAI

from .llm import make_openrouter_client


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...

    @property
    def dim(self) -> int: ...


class OpenRouterEmbedder:
    """API de embeddings do OpenRouter, compatível com OpenAI (§2.1).

    - lotes de `batch_size`; resposta reordenada por `index`;
    - cache em disco por (modelo, sha256(texto));
    - retry com backoff exponencial em 429/5xx;
    - saída sempre normalizada em L2 (Eqs. 2 e 4 dependem disso).
    """

    def __init__(
        self,
        model: str,
        batch_size: int = 128,
        cache_dir: Path | None = None,
        client: OpenAI | None = None,
        max_attempts: int = 6,
    ):
        self.model = model
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.client = client or make_openrouter_client()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            (self.cache_dir / self._safe_model()).mkdir(parents=True, exist_ok=True)
        self._dim: int | None = None

    def _safe_model(self) -> str:
        return self.model.replace("/", "_")

    def _cache_path(self, text: str) -> Path:
        digest = hashlib.sha256(f"{self.model}\x00{text}".encode()).hexdigest()
        return self.cache_dir / self._safe_model() / f"{digest}.npy"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        results: list[np.ndarray | None] = [None] * len(texts)
        missing: list[int] = []
        for i, text in enumerate(texts):
            path = self._cache_path(text) if self.cache_dir else None
            if path and path.exists():
                results[i] = np.load(path)
            else:
                missing.append(i)
        for start in range(0, len(missing), self.batch_size):
            batch_idx = missing[start : start + self.batch_size]
            batch_texts = [texts[i] for i in batch_idx]
            vectors = self._request(batch_texts)
            for i, vec in zip(batch_idx, vectors):
                results[i] = vec
                if self.cache_dir:
                    np.save(self._cache_path(texts[i]), vec)
        mat = np.stack(results).astype(np.float32)
        return _l2_normalize(mat)

    def _request(self, batch_texts: list[str]) -> list[np.ndarray]:
        last_exc: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                resp = self.client.embeddings.create(model=self.model, input=batch_texts)
                out: list[np.ndarray | None] = [None] * len(batch_texts)
                for item in resp.data:
                    out[item.index] = np.asarray(item.embedding, dtype=np.float32)
                if any(v is None for v in out):
                    raise ValueError("resposta de embedding incompleta")
                return out  # type: ignore[return-value]
            except APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status == 429 or (status is not None and status >= 500):
                    last_exc = exc
                    time.sleep(min(2**attempt + random.random(), 60.0))
                    continue
                raise
        raise RuntimeError(f"embeddings falharam após {self.max_attempts} tentativas") from last_exc

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed([""])[0].shape[0])
        return self._dim
