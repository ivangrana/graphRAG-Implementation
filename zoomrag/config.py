"""Configuração do ZoomRAG (§4)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass
class ZoomRAGConfig:
    # DocZoom (padrões do artigo, §5.2 / Tabela 14)
    alpha: float = 0.8
    num_iters: int = 5
    top_k_docs: int = 10
    sparsify_std_mult: float = 3.0

    # ChunkZoom
    beta: float = 0.9
    sigma: float = 1.0
    omega: float = 0.5
    chunk_keep_ratio: float = 0.7
    chunk_solver: Literal["closed_form", "iterative"] = "closed_form"
    max_chunks: int | None = None

    # Modelos
    embed_model: str = "openai/text-embedding-3-small"
    embed_batch_size: int = 128
    query_prefix: str = ""
    passage_prefix: str = ""
    ner_model: str = "openai/gpt-4o-mini"
    answer_model: str = "openai/gpt-4o-mini"
    llm_max_concurrency: int = 8
    llm_timeout_s: float = 60.0

    # Paralelismo
    batch_size: int = 64
    device: str = "cpu"

    # Chaves de ablação (Tabela 4)
    use_chunkzoom: bool = True
    use_entity_nodes: bool = True
    use_query_entity_links: bool = True
    use_doc_doc_links: bool = True
    use_chunk_semantic: bool = True
    use_chunk_temporal: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ZoomRAGConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})
