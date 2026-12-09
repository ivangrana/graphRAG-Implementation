"""Fakes determinísticos sem rede (testes e modo demonstração da interface)."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from .embed import Embedder
from .index import Document


class FakeLLM:
    """NER: extrai sequências capitalizadas do passage; resposta: Thought/Answer fixo."""

    def __init__(self, fail_json_times: int = 0):
        self.fail_json_times = fail_json_times
        self.calls = 0

    def complete(self, messages, *, model, temperature=0.0, json_mode=False, max_tokens=None):
        self.calls += 1
        content = messages[-1]["content"]
        if "Named Entity Recognition" in content or "Reconhecimento de Entidades" in content:
            if self.fail_json_times > 0:
                self.fail_json_times -= 1
                return "isto não é json"
            passage = content.rsplit("Passage:", 1)[-1]
            names = re.findall(r"[A-ZÀ-Ý][a-zà-ÿ]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+)*", passage)
            entities = sorted({n.strip() for n in names})[:5]
            return json.dumps({"entities": [{"entity": e} for e in entities]})
        return "Thought: I read the context.\nAnswer: Paris"


class FakeEmbedder(Embedder):
    """Vetores determinísticos por hash do texto, L2-normalizados."""

    def __init__(self, dim: int = 32):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            vec = rng.normal(size=self._dim).astype(np.float32)
            out[i] = vec / max(np.linalg.norm(vec), 1e-12)
        return out


def make_corpus(n_docs: int = 12) -> list[Document]:
    subjects = ["Alice", "Bob", "Carol", "Dave"]
    places = ["Paris", "Rome", "Madrid", "Oslo"]
    docs = []
    for i in range(n_docs):
        s = subjects[i % len(subjects)]
        p = places[(i // 2) % len(places)]
        text = (
            f"{s} is a scientist who studies rivers. "
            f"Last year {s} visited {p} for a conference. "
            f"The trip to {p} was {s}'s first abroad."
        )
        docs.append(Document(id=f"doc{i}", title=f"Doc {i}: {s}", text=text))
    return docs
