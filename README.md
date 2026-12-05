# ZoomRAG

Implementação em Python de **ZoomRAG: Hierarchical Random-walk Zooming across Multi-scale
Information Graphs for Fast and Accurate RAG** (Hu et al., Findings of ACL 2026),
seguindo a especificação completa em [`ZOOMRAG_SPEC.pt-BR.md`](./ZOOMRAG_SPEC.pt-BR.md).

## Como funciona

O ZoomRAG recupera evidências em duas etapas, ambas com passeios aleatórios com reinício
(PageRank personalizado) — sem construção de grafo de conhecimento (só NER + embeddings):

| Etapa | Grafo | O que faz |
|---|---|---|
| **Índice offline** | Matriz compartilhada `M` (docs × entidades) | NER + embeddings + matriz doc–doc esparsificada, construída uma vez |
| **DocZoom** (grossa) | Grafo tripartido global `G_global` | Passeio em lote → top-K documentos + scores de entidades |
| **ChunkZoom** (fina) | Grafo bipartido local `G_local` | Passeio em forma fechada → chunks de evidência ranqueados |
| **Geração** | — | LLM com chain-of-thought (Fig. 7) |

O lote do DocZoom compartilha **uma única cópia de `M`** (paralelismo algorítmico, §3.3):
o estado de cada consulta fica separado, então consultas não interferem umas nas outras —
propriedade verificada por teste de equivalência contra a versão de consulta única.

## Requisitos

- [`uv`](https://docs.astral.sh/uv/) e Python 3.11+
- Chave da [API do OpenRouter](https://openrouter.ai/keys) (embeddings, NER e geração)

## Instalação

```bash
uv sync                 # dependências (CPU)
uv sync --extra gpu     # inclui o extra torch
export OPENROUTER_API_KEY=sk-or-...
```

## Início rápido

```python
from pathlib import Path
from zoomrag import ZoomRAG, ZoomRAGConfig
from zoomrag.embed import OpenRouterEmbedder
from zoomrag.index import Document
from zoomrag.llm import OpenRouterLLM

corpus = [
    Document(id="d1", title="Hamlet", text="Hamlet é uma tragédia escrita por William Shakespeare..."),
    # ...
]

cfg = ZoomRAGConfig()
llm = OpenRouterLLM(timeout=cfg.llm_timeout_s)
embedder = OpenRouterEmbedder(
    cfg.embed_model, batch_size=cfg.embed_batch_size, cache_dir=Path(".cache/embeddings")
)

# Constrói o índice (uma vez) e já fica pronto para consultar
rag = ZoomRAG.build(corpus, cfg, llm, embedder, out_dir=Path("index"))

# Consulta
result = rag.retrieve("quem escreveu Hamlet?")
result.docs     # [(doc_idx, score), ...] top-K documentos
result.chunks   # [(chunk_idx, score), ...] evidência ordenada por relevância
result.timings  # tempo de cada subetapa (NER, embedding, passeios...)

print(rag.answer("quem escreveu Hamlet?").answer)
```

### Carregar um índice existente

```python
rag = ZoomRAG.load(Path("index"), llm, embedder)
```

O `load()` recusa um índice gerado com outro `embed_model` e avisa se o `ner_model`
da consulta difere do usado no índice.

### Acréscimo incremental

```python
rag.add_documents([Document(id="d2", title="Novo doc", text="...")])
```

Novos docs ampliam linhas/colunas de `A_dd` e `A_ed` e o vocabulário de entidades,
sem reconstruir o resto do índice (§5.3).

### Consultas em lote

```python
results = rag.retrieve_batch(queries)  # DocZoom compartilha M entre todo o lote
answers = rag.answer_batch(queries)
```

## Configuração

`ZoomRAGConfig` cobre os hiperparâmetros do artigo e as chaves de ablação da Tabela 4:

```python
cfg = ZoomRAGConfig(
    # DocZoom (padrões do artigo, §5.2)
    alpha=0.8,               # probabilidade de reinício do passeio grosso
    num_iters=5,             # T fixo (não roda até convergir)
    top_k_docs=10,           # K documentos para o ChunkZoom
    sparsify_std_mult=3.0,   # regra média + 3·desvio (§3.1)
    # ChunkZoom
    beta=0.9, sigma=1.0, omega=0.5,
    chunk_keep_ratio=0.7,    # mantém os 70% melhores chunks
    chunk_solver="closed_form",
    # Modelos (ids do OpenRouter)
    embed_model="openai/text-embedding-3-small",
    ner_model="openai/gpt-4o-mini",
    answer_model="openai/gpt-4o-mini",
    # Ablações (Tabela 4)
    use_chunkzoom=True,
    use_entity_nodes=True,
    use_query_entity_links=True,
    use_doc_doc_links=True,
    use_chunk_semantic=True,
    use_chunk_temporal=True,
)
```

Caches em disco (NER e embeddings) tornam a indexação **retomável**: reconstruir o índice
não paga de novo chamadas já feitas.

## Benchmark (§12)

```bash
uv run python -m zoomrag.eval.run_benchmark \
    --corpus corpus.jsonl \
    --questions questions.jsonl \
    --index-dir index/ \
    --limit 1000 \
    --batch-size 64 \
    --answers        # opcional: também gera respostas (EM/F1)
```

Formatos esperados (JSONL):
- `corpus.jsonl` — `{"id": str, "title": str, "text": str}`
- `questions.jsonl` — `{"question": str, "answers": [str, ...], "supporting_ids": [str, ...]}`

Métricas: EM e F1 por token (normalização SQuAD), recall de evidência e
RTPQ (média/P95/P99 por consulta).

## Testes

```bash
uv run pytest
```

A suíte cobre os critérios de aceitação da spec sem chamadas de rede (fakes determinísticos):

- §7.4 — DocZoom em lote ≡ versão single (`atol=1e-10`); baseline acoplada dá resultados
  diferentes (falha do Apêndice H)
- §8.5 — forma fechada ≡ iterativa (`atol=1e-8`); saída não negativa; ranking estável
- Índice: construção, gravação/carga, regra média+3σ, reescala de blocos, acréscimo incremental
- Pipeline ponta a ponta, ablações e parsing tolerante do NER

## Estrutura

```
zoomrag/
  config.py          # dataclass ZoomRAGConfig (§4)
  llm.py             # cliente OpenRouter + protocolo LLMClient (§2.2)
  embed.py           # protocolo Embedder + OpenRouterEmbedder (§2.1)
  ner.py             # NER via LLM, prompt da Fig. 6 (§11.1)
  chunking.py        # documento -> chunks de sentença
  index.py           # construção/gravação/carga/acréscimo do índice (§5)
  graph_utils.py     # esparsificação, reescala de blocos, colnorm (§3.1–3.2)
  doczoom.py         # passeio grosso: single + batch (§7)
  chunkzoom.py       # grafo local + passeio fino (§8)
  generate.py        # prompt de resposta CoT, Fig. 7 (§9)
  pipeline.py        # ZoomRAG.query / query_batch / answer (§10)
  eval/              # EM/F1, recall, RTPQ, run_benchmark (§12)
tests/
```

## Notas de fidelidade à spec

- Decisões marcadas como **[DECISÃO]** na spec (σ, ω, reescala de blocos, matching exato
  de entidades, etc.) foram implementadas conforme a escolha documentada nela.
- Além dos arquivos listados na §5.2, o índice persiste `A_dd.npz`, `A_ed.npz` e
  `entity_surfaces.json` — necessários para o acréscimo incremental da §5.3.
- O backend GPU (torch) está disponível como extra, mas o caminho de produção testado é CPU.
- Números alvo da Tabela 1 (66,70/74,33 em 2Wiki etc.) valem para GPT-4o-mini + Jina v3;
  com embeddings do OpenRouter servem só como referência aproximada.
