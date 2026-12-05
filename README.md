# ZoomRAG

Implementação em Python de *ZoomRAG: Hierarchical Random-walk Zooming across Multi-scale
Information Graphs for Fast and Accurate RAG* (Hu et al., Findings of ACL 2026), seguindo a
especificação em `ZOOMRAG_SPEC.pt-BR.md`.

## Instalação

Requer `uv` e Python 3.11+.

```bash
uv sync                 # instala dependências (CPU)
uv sync --extra gpu     # inclui o backend torch para GPU
```

Configure a chave do OpenRouter:

```bash
export OPENROUTER_API_KEY=...
```

## Uso

```python
from pathlib import Path
from zoomrag import ZoomRAG, ZoomRAGConfig
from zoomrag.llm import OpenRouterLLM
from zoomrag.embed import OpenRouterEmbedder

cfg = ZoomRAGConfig()
llm = OpenRouterLLM(timeout=cfg.llm_timeout_s)
embedder = OpenRouterEmbedder(cfg.embed_model, batch_size=cfg.embed_batch_size, cache_dir=Path(".cache"))

rag = ZoomRAG.build(corpus, cfg, llm, embedder, out_dir=Path("index"))
result = rag.retrieve("quem escreveu Hamlet?")
print(rag.answer("quem escreveu Hamlet?").answer)
```

## Testes

```bash
uv run pytest
```
