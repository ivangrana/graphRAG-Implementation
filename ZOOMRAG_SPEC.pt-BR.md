# ZoomRAG — Especificação de implementação em Python

Fonte: Hu et al., *ZoomRAG: Hierarchical Random-walk Zooming across Multi-scale Information Graphs for Fast and Accurate RAG*, Findings of ACL 2026, pp. 32840–32859.

Esta especificação transforma o artigo em um projeto Python implementável. O que o artigo afirma vem citado por equação, seção ou tabela. O que o artigo deixa em aberto está marcado como **[DECISÃO]**, junto com a escolha feita aqui. Essas escolhas podem ser alteradas pela configuração.

---

## 1. Visão geral

O ZoomRAG recupera evidências em duas etapas, da granularidade grossa para a fina. As duas etapas usam passeios aleatórios com reinício (PageRank personalizado) sobre grafos que combinam tipos diferentes de nós.

| Etapa | Grafo | Nós | Saída |
|---|---|---|---|
| **Índice offline** | Matriz compartilhada documento–entidade **M** | n documentos + m entidades | Construída uma vez e reutilizada em toda consulta |
| **DocZoom** (grossa) | Grafo tripartido global G_global | consulta + n docs + m entidades | Top-K documentos e scores de relevância das entidades |
| **ChunkZoom** (fina) | Grafo bipartido local G_local | l chunks + h entidades dos top-K docs | Chunks de evidência ranqueados |
| **Geração** | — | — | Resposta do LLM com chain-of-thought |

Propriedades principais que a implementação precisa preservar:
- **Sem construção de grafo de conhecimento.** O índice offline precisa só de NER e embeddings (nenhuma extração de triplas).
- **Arestas dentro de cada partição.** Arestas semânticas doc–doc no grafo global e arestas temporais e semânticas chunk–chunk no grafo local. A ablação da Tabela 4 mostra que elas importam: removê-las custa 14% e 10% de F1.
- **Nó da consulta mantido como nó de reinício** em toda iteração (Apêndice G).
- **DocZoom com paralelismo algorítmico.** Um lote de k consultas compartilha uma única cópia de M. O estado de cada consulta fica separado, então as consultas não interferem umas nas outras (§3.3, Apêndice H).

---

## 2. Dependências

| Finalidade | Biblioteca |
|---|---|
| Álgebra linear | `numpy`, `scipy.sparse` |
| Passeio em lote na GPU (opcional) | `torch` (matmul esparso CSR) |
| Embeddings | API de embeddings do OpenRouter (`POST https://openrouter.ai/api/v1/embeddings`, compatível com OpenAI) via SDK `openai` com `base_url` trocada; vetores normalizados em L2 localmente. Ver §2.1 |
| LLM para NER e respostas | OpenRouter (`POST https://openrouter.ai/api/v1/chat/completions`, compatível com OpenAI) via SDK `openai`, atrás do protocolo `LLMClient`. Ver §2.2 |
| Divisão em sentenças | `pysbd` ou `nltk.sent_tokenize` |
| Persistência | `numpy.savez` / `scipy.sparse.save_npz`, JSON para vocabulários |
| Avaliação | EM/F1 próprios (normalização no estilo SQuAD) |

Versão alvo do Python: 3.11 ou superior.

### 2.1 Embeddings via OpenRouter

O artigo usa `jina-embeddings-v3` rodando localmente. Esta implementação usa a API de embeddings do OpenRouter.

- **Endpoint:** `POST https://openrouter.ai/api/v1/embeddings`, no formato da API de embeddings da OpenAI. Os modelos disponíveis são listados em `GET https://openrouter.ai/api/v1/embeddings/models`.
- **Autenticação:** chave lida da variável de ambiente `OPENROUTER_API_KEY`. Nunca gravar a chave no índice nem no `config.json`.
- **Cliente:** SDK `openai` com `base_url="https://openrouter.ai/api/v1"`:
  ```python
  class OpenRouterEmbedder(Embedder):
      def __init__(self, model: str, batch_size: int = 128, cache_dir: Path | None = None):
          self.client = OpenAI(base_url="https://openrouter.ai/api/v1",
                               api_key=os.environ["OPENROUTER_API_KEY"])
          ...
      def embed(self, texts: list[str]) -> np.ndarray:   # (len(texts), d), float32, normalizado em L2
          # lotes de batch_size; cache em disco por (modelo, sha256(texto));
          # retry com backoff exponencial em 429/5xx; reordenar a resposta por `index`
  ```
- **Modelo:** configurável em `embed_model`. Padrão: `openai/text-embedding-3-small`. **[DECISÃO]** Conferir na listagem de modelos se o modelo escolhido está disponível. O mesmo modelo precisa ser usado no índice e nas consultas; `config.json` guarda o nome do modelo e a dimensão `d`, e `load()` recusa um índice gerado com outro modelo.
- **Sem adaptadores de tarefa.** O Jina v3 usa adaptadores separados para consulta (`retrieval.query`) e passagem (`retrieval.passage`). A API compatível com OpenAI não tem esse parâmetro, então consultas e documentos usam o mesmo `embed()`. Se o modelo escolhido recomendar prefixos de instrução (por exemplo, `"query: "` / `"passage: "`), expor `query_prefix` e `passage_prefix` na configuração (padrão vazio).
- **Normalização:** sempre normalizar em L2 no cliente, mesmo que o provedor já devolva vetores normalizados. Os pesos `exp(cos(·,·))` das Eqs. 2 e 4 dependem disso.
- **Custo:** a indexação gera embeddings de todos os documentos e de todas as sentenças (dezenas de milhares de chamadas nos datasets do artigo). O cache em disco evita pagar de novo ao reconstruir o índice.
- **Efeito nos resultados:** trocar o modelo de embedding muda os números da Tabela 1. A regra de esparsificação (média + 3·desvio por linha) é relativa, então continua valendo sem ajuste, mas os alvos da §12 deixam de ser uma comparação exata.

### 2.2 LLM via OpenRouter

O NER (Fig. 6) e a geração de respostas (Fig. 7) também passam pelo OpenRouter.

- **Endpoint:** `POST https://openrouter.ai/api/v1/chat/completions`, no formato de chat completions da OpenAI.
- **Cliente compartilhado:** um único `OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])`, criado numa fábrica `make_openrouter_client()` e usado tanto pelo `OpenRouterEmbedder` quanto pelo `OpenRouterLLM`.
- **Interface:**
  ```python
  class LLMClient(Protocol):
      def complete(self, messages: list[dict], *, model: str, temperature: float = 0.0,
                   json_mode: bool = False, max_tokens: int | None = None) -> str: ...

  class OpenRouterLLM(LLMClient):
      # chat.completions.create(model=..., messages=..., temperature=...)
      # json_mode=True -> response_format={"type": "json_object"} quando o modelo suporta
      # retry com backoff exponencial em 429/5xx; timeout configurável
  ```
- **Modelos:** ids no formato do OpenRouter, separados por tarefa:
  - `ner_model = "openai/gpt-4o-mini"`, o mesmo modelo do artigo.
  - `answer_model = "openai/gpt-4o-mini"`, o mesmo modelo do artigo. Pode ser trocado (o Apêndice F usa GPT-4o) sem reconstruir o índice.
- **NER:** chamar com `json_mode=True` e temperatura 0. O parser continua tolerante, porque nem todo modelo respeita `response_format`: remover cercas de markdown, extrair o primeiro objeto `{...}` e validar o campo `entities`. Até 2 novas tentativas por documento quando o JSON vier inválido.
- **Concorrência na indexação:** o NER dos documentos é o maior custo offline. Rodar as chamadas em paralelo com um pool limitado (`llm_max_concurrency`, padrão 8), respeitando os limites de taxa da conta. O cache em disco (chave = modelo + hash do prompt) torna a indexação retomável depois de uma falha.
- **Trocar o modelo de NER exige reconstruir o índice**, porque o vocabulário de entidades muda. Guardar `ner_model` no `config.json`. O `load()` avisa quando o modelo de NER da consulta é diferente do usado no índice, já que a ligação de entidades por correspondência exata depende de o NER normalizar os nomes do mesmo jeito.
- **Latência:** o NER da consulta é uma chamada de LLM por consulta e domina o tempo de recuperação. Em `retrieve_batch`, disparar essas chamadas em paralelo antes do DocZoom em lote. O RTPQ reportado deve separar o tempo do LLM do tempo dos passeios aleatórios.

---

## 3. Estrutura do pacote

```
zoomrag/
  config.py          # dataclass ZoomRAGConfig
  llm.py             # make_openrouter_client(), protocolo LLMClient + OpenRouterLLM (§2.2)
  embed.py           # protocolo Embedder + OpenRouterEmbedder (§2.1)
  ner.py             # NER via LLM (prompt da Fig. 6), normalização de entidades
  chunking.py        # documento -> chunks de sentenças
  index.py           # construção / gravação / carga / acréscimo do índice offline
  graph_utils.py     # esparsificação, reescala de blocos, normalização por coluna
  doczoom.py         # passeio grosso: versão única + lote com paralelismo algorítmico
  chunkzoom.py       # grafo local + passeio em forma fechada
  generate.py        # prompt de resposta CoT (Fig. 7), parsing da resposta
  pipeline.py        # ZoomRAG.query / ZoomRAG.query_batch
  eval/
    metrics.py       # EM, F1, recall de evidência, RTPQ
    run_benchmark.py # 2Wiki / HotpotQA / MuSiQue
tests/
```

---

## 4. Configuração

```python
@dataclass
class ZoomRAGConfig:
    # DocZoom (padrões do artigo, §5.2 / Tabela 14)
    alpha: float = 0.8          # probabilidade de reinício, passeio grosso
    num_iters: int = 5          # T, iterações do passeio grosso (fixo, NÃO roda até convergir)
    top_k_docs: int = 10        # K
    sparsify_std_mult: float = 3.0   # mantém entradas > média + 3*desvio por linha (§3.1)

    # ChunkZoom
    beta: float = 0.9           # probabilidade de reinício, passeio fino
    sigma: float = 1.0          # [DECISÃO] largura da gaussiana temporal; o artigo testa {0.5,1,2,4}, pouco sensível (Fig. 5a)
    omega: float = 0.5          # [DECISÃO] mistura temporal/semântica; o artigo testa 0.1–0.9, pouco sensível (Fig. 5b)
    chunk_keep_ratio: float = 0.7    # mantém os 70% melhores chunks (§3.2)
    chunk_solver: Literal["closed_form", "iterative"] = "closed_form"  # Apêndice E: forma fechada é a melhor

    # Modelos
    embed_model: str = "openai/text-embedding-3-small"   # id de modelo do OpenRouter (§2.1)
    embed_batch_size: int = 128
    query_prefix: str = ""
    passage_prefix: str = ""
    ner_model: str = "openai/gpt-4o-mini"      # id de modelo do OpenRouter (§2.2)
    answer_model: str = "openai/gpt-4o-mini"   # id de modelo do OpenRouter (§2.2)
    llm_max_concurrency: int = 8
    llm_timeout_s: float = 60.0

    # Paralelismo
    batch_size: int = 64        # Tabela 13: a latência estabiliza por volta de 64–256
    device: str = "cpu"         # ou "cuda" para o backend torch
```

---

## 5. Indexação offline (`index.py`)

### 5.1 Entradas
`corpus: list[Document]`, onde `Document = {id: str, title: str, text: str}`.

### 5.2 Passos

1. **NER dos documentos.** Rodar o prompt da Fig. 6 (§11.1) uma vez por documento e fazer o parsing de `{"entities":[{"entity": ...}]}`.
   - Normalizar as strings de entidade para gerar a chave do vocabulário: Unicode NFKC, minúsculas, espaços colapsados, pontuação removida das pontas. Guardar a forma de superfície mais frequente para exibição.
   - Resultado: `entity_vocab: dict[str, int]` (m entidades) e `doc_entities: list[set[int]]`.
   - Repetir a chamada quando o JSON vier malformado. Se falhar de vez, retornar conjunto vazio e registrar no log.
   - Guardar as respostas em cache no disco (chave = hash do texto do doc). Este é o principal custo offline.

2. **Embeddings dos documentos.** `P ∈ R^{n×d}`, normalizados em L2, gerados com `OpenRouterEmbedder.embed(passage_prefix + texto)` (§2.1).

3. **Matriz doc–doc** (Eq. 2): `A_dd(i1,i2) = exp(cos(p_i1, p_i2))`, com a diagonal zerada.
   - n pode chegar a ~12 mil, o que dá ~144 milhões de entradas densas. Calcular em **blocos de linhas** (por exemplo, 1024 linhas por vez). Para cada bloco, calcular `exp(P_blk @ P.T)`, zerar as autoentradas e então **esparsificar cada linha**: manter as entradas `> média_linha + 3·desvio_linha` (média e desvio sobre as entradas fora da diagonal daquela linha). Guardar o resultado em CSR.
   - **[DECISÃO]** A relação é simétrica, mas esparsificar linha a linha pode quebrar a simetria. Manter direcional, como o artigo descreve; não simetrizar.

4. **Matriz doc–entidade** (Eq. 2): `A_ed(j,i) = 1 se e_j ∈ p_i`. Binária e esparsa, formato (m × n).

5. **Reescala dos blocos** (§3.2, último parágrafo): "os sub-blocos são reescalados para ter o mesmo peso médio".
   - **[DECISÃO]** Escalar cada sub-bloco para que a média das entradas **não nulas** seja 1,0. Aplicar a `A_dd`, `A_ed`, `A_ed^T` e (online) aos blocos da consulta.

6. **Montar a matriz compartilhada M** ((n+m)×(n+m), Eq. 6). Ordem dos nós: `[docs 0..n-1, entidades n..n+m-1]`:
   ```
   M = [[ A_dd      , A_ed^T ],     # linhas de docs
        [ A_ed      , 0      ]]     # linhas de entidades; sem arestas entidade–entidade
   ```
   A indexação segue a Eq. 1: linhas são destinos e colunas são origens, porque Ã é normalizada por **coluna** e r é um vetor coluna. Pré-calcular `colsum_M = M.sum(axis=0)` (tamanho n+m).

7. **Armazenamento de chunks.** Dividir cada documento em sentenças, mantendo a ordem (posição da sentença = índice temporal). Para cada chunk, registrar os ids de entidade do conjunto daquele documento cuja forma normalizada aparece no texto normalizado da sentença.
   - **[DECISÃO]** O artigo fala em "relações sentença–entidade", mas não diz como as entidades de cada chunk são encontradas. Casar strings com a saída do NER do documento evita uma segunda passada do LLM.
   - **[DECISÃO]** Os embeddings dos chunks são calculados **offline** e guardados em cache. Isso difere da Tabela 11, que gera os embeddings dos chunks online. Reduz a latência da consulta e os scores saem iguais.

8. **Persistir:** `M.npz`, `colsum_M.npy`, `doc_emb.npy`, `entity_vocab.json`, `docs.jsonl`, `chunks.jsonl` (doc_id, posição, texto, entity_ids), `chunk_emb.npy`, `config.json`.

### 5.3 Acréscimo incremental
Documentos novos acrescentam linhas e colunas em `A_dd` (a linha e a coluna de cada doc novo, esparsificadas da mesma forma) e em `A_ed`, e ampliam o vocabulário. Depois, recalcular os fatores de escala dos blocos e `colsum_M`. O resto do índice não precisa ser reconstruído (§5.1, "altamente escalável").

---

## 6. Online: pré-processamento da consulta

Para cada consulta q:
1. **NER da consulta** com o mesmo prompt da Fig. 6. Normalizar as entidades e buscá-las em `entity_vocab` por correspondência exata. Entidades fora do vocabulário são descartadas.
   - **[DECISÃO]** Só correspondência exata. Ligação aproximada ou por embedding é uma extensão possível e fica fora do escopo.
2. **Embedding da consulta** com `OpenRouterEmbedder.embed(query_prefix + consulta)`, normalizado em L2. É uma chamada de rede por consulta (ou uma por lote em `retrieve_batch`), e entra no tempo de RTPQ.
3. **Vetor de ligações da consulta** `H_q ∈ R^{1×(n+m)}`:
   - parte dos docs: `exp(cos(q, p_i))`, esparsificada com a mesma regra média + 3·desvio sobre os n valores e depois reescalada para média 1 nas entradas não nulas.
   - parte das entidades: `1` para cada entidade da consulta encontrada, depois reescalada (num bloco binário isso não muda nada).
   - A consulta não tem autolaço (Eq. 1).

---

## 7. DocZoom: passeio grosso (`doczoom.py`)

### 7.1 Versão de referência para uma consulta
Montar o grafo completo `A` ((1+n+m)² esparso) da Eq. 1, normalizar por coluna para obter `Ã` e iterar a Eq. 3:

```
r(0) = one_hot(consulta)          # índice 0
r(t) = (1-α)·Ã·r(t-1) + α·r(0),   t = 1..T
```

Rodar exatamente T = 5 iterações. Apêndice E: na etapa grossa, um T pequeno e fixo funciona melhor do que rodar até convergir.

**Colunas sem saída** (soma da coluna zero, como um documento isolado): **[DECISÃO]** deixar a coluna zerada. A massa de probabilidade desse nó vaza do passeio e o termo de reinício devolve massa a cada passo. Os rankings continuam corretos, mas r não soma 1. Não renormalizar.

Esta versão existe para servir de **oráculo de teste** para a 7.2.

### 7.2 Versão em lote com paralelismo algorítmico (caminho de produção)
Entradas: `M` e `colsum_M` compartilhados, mais o lote `H ∈ R^{k×(n+m)}` (uma linha H_i por consulta, esparsa).
O estado fica dividido em dois: `rq ∈ R^{k}` (a massa do próprio nó de cada consulta) e `R ∈ R^{k×(n+m)}` (massa em docs e entidades).

Derivação a partir das Eqs. 6–9. A coluna j+1 de A_i soma `H_ij + colsum_M[j]`. A coluna 0 soma `Σ_j H_ij`.

```python
denom = H + colsum_M[None, :]                 # k×(n+m); só as entradas não nulas de H variam por consulta
Hn    = H / H.sum(axis=1, keepdims=True)      # H normalizada por linha (H̃); tratar linhas zeradas
rq, R = ones(k), zeros(k, n+m)                # r(0): toda a massa no nó da consulta
rq0, R0 = rq.copy(), R.copy()
for t in range(T):
    Z      = R / denom                        # z_ij (Eq. 7); definir 0/0 = 0
    rq_new = (H.multiply(Z)).sum(axis=1)      # primeira linha da Eq. 9: 1ᵀ(H ⊙ Z)ᵀ
    R_new  = Hn * rq[:, None] + (M @ Z.T).T   # segunda linha da Eq. 9 (ver nota sobre M abaixo)
    rq = (1-α)*rq_new + α*rq0                 # reinício (R_final, §3.3)
    R  = (1-α)*R_new  + α*R0
```

Nota sobre o termo com M. A atualização do nó u é `Σ_j M[u,j]·z_j`, que é `(M @ Z.T)` no formato nós × consultas. Transpor de volta para k × (n+m). A Eq. 9 escreve isso como `(Z·M)ᵀ`, o que pressupõe M simétrica. M **não** é simétrica depois da esparsificação por linha e da reescala dos blocos, então implementar `M @ Zᵀ` exatamente como derivado.

Notas de implementação:
- `M` fica em uma única cópia (CSR). A memória por consulta é O(γ(n+m)) (Apêndice A, Tabela 6). **Nunca** montar uma matriz (1+n+m)² separada para cada consulta. Isso é o esquema "paralelismo de dados ingênuo", que estoura a memória com 27 consultas (Fig. 3a).
- Manter `H` esparsa. `denom` só muda nas posições não nulas de H, então calcular `Z = R / colsum_M` e depois corrigir as entradas nessas posições.
- Backend torch: `torch.sparse.mm(M_csr, Z.T)` na GPU.

### 7.3 Saídas
- `top_docs`: os K índices de documento com maior `R[:, :n]`.
- `entity_scores`: `R[:, n:]`, que alimenta o ChunkZoom.

### 7.4 Teste de aceitação
Para corpora pequenos aleatórios (n≈50, m≈80, k≈8), o `R` em lote precisa ser igual ao `r[1:]` da versão de consulta única para toda consulta, com `atol=1e-10`. Isso prova que o lote não tem interferência entre consultas. Verificar também que uma linha de base **acoplada** (todas as consultas numa única matriz compartilhada) dá resultados *diferentes*, reproduzindo a falha do Apêndice H.

---

## 8. ChunkZoom: passeio fino (`chunkzoom.py`)

Esta etapa roda separadamente para cada consulta. É pequena (dezenas de nós) e pode ser paralelizada com um pool de processos ou threads na CPU (§3.3).

### 8.1 Grafo local (Eq. 4)
- Chunks: todos os chunks de sentença dos top-K documentos (l chunks). Cada um tem `(doc_id, pos)`.
- Entidades: a união dos ids de entidade dos chunks (h entidades).
- `B_ce(i,j) = 1 se e_j ∈ c_i` (l × h).
- Temporal: `Bt(i,j) = exp(-(pos_i - pos_j)² / (2σ²))` se os dois chunks estão no **mesmo documento**, senão 0.
- Semântica: `Bs(i,j) = exp(cos(c_i, c_j))` para todos os pares de chunks.
- **[DECISÃO]** Zerar a diagonal de Bt e Bs (sem autolaços em chunks). O artigo só diz que entidades não têm autolaço. Sem essa escolha, o kernel temporal daria peso exp(0) = 1 a todo autolaço.
- `B_cc = ω·colnorm(Bt) + (1-ω)·colnorm(Bs)`. Colunas que somam zero ficam zeradas.
- Montar `B = [[B_cc, B_ce], [B_ceᵀ, 0]]` ((l+h)²). Aplicar a mesma reescala de blocos da 5.5 e então normalizar por coluna para obter `B̃`.

### 8.2 Distribuição inicial
`y(0)`: entradas dos chunks são 0. As entradas das entidades vêm dos `entity_scores` do DocZoom para essas h entidades. **[DECISÃO]** Normalizar y(0) em L1. Se todos os scores de entidade forem 0, usar um y(0) uniforme sobre os chunks.

### 8.3 Resolução
- `closed_form` (padrão, Apêndice E, Eq. 10): `y = β · solve(I - (1-β)·B̃, y0)`. Usar `np.linalg.solve` numa matriz densa, já que l+h fica na casa das dezenas.
- `iterative`: Eq. 5 por T passos. Manter para a ablação da Tabela 8.

### 8.4 Seleção
Ranquear os chunks por `y[:l]` e manter os `ceil(0.7·l)` melhores (§3.2). Ordenar o contexto por score, do maior para o menor.
**[DECISÃO]** O artigo também menciona uma configuração "top-k = 10 unificada", mas não diz como ela interage com a regra dos 70%. Expor um limite opcional `max_chunks` (padrão `None`).

### 8.5 Testes de aceitação
- Com T grande, a solução iterativa coincide com a forma fechada (atol 1e-8).
- A saída da forma fechada é não negativa e o ranking de chunks é estável.

---

## 9. Geração (`generate.py`)

- Contexto: os chunks selecionados, cada um formatado com o título do documento, unidos por quebras de linha.
- Usar o prompt da Fig. 7 (§11.2) com temperatura 0, chamando `OpenRouterLLM.complete(model=answer_model)`. O bloco `System:` vira a mensagem `system` e o bloco `User:` vira a mensagem `user`.
- Extrair o texto depois do último `Answer:`. Se o marcador não existir, usar a resposta inteira sem espaços nas pontas.

---

## 10. API do pipeline (`pipeline.py`)

```python
class ZoomRAG:
    @classmethod
    def build(cls, corpus: list[Document], cfg: ZoomRAGConfig, llm: LLMClient, embedder: Embedder, out_dir: Path) -> "ZoomRAG": ...
    @classmethod
    def load(cls, index_dir: Path, llm: LLMClient, embedder: Embedder) -> "ZoomRAG": ...
    def add_documents(self, docs: list[Document]) -> None: ...
    def retrieve(self, query: str) -> RetrievalResult: ...            # docs, chunks, scores, tempos
    def retrieve_batch(self, queries: list[str]) -> list[RetrievalResult]: ...  # DocZoom com paralelismo algorítmico
    def answer(self, query: str) -> Answer: ...
    def answer_batch(self, queries: list[str]) -> list[Answer]: ...
```

`RetrievalResult` registra o tempo de cada subetapa: NER, embedding, ligações da consulta, passeio global, montagem do grafo local, passeio local, ranqueamento. Esses tempos são necessários para reproduzir as Tabelas 11–13.

---

## 11. Prompts (literais do artigo)

Os prompts ficam em inglês, exatamente como no artigo: traduzi-los mudaria o método e os resultados esperados.

### 11.1 NER (Fig. 6)
```
You are a professional Named Entity Recognition system. Please analyze the text, perform Named Entity Recognition, extract the key entities, and minimize the extraction of irrelevant ones. Follow the rules below when analyzing and extracting entities from the input text. Do not output in markdown codeblock.
Extraction Rules:
1. Return strictly formatted JSON
2. Extract only proper nouns and named entities, avoiding generic or common terms
3. Perform entity disambiguation:
- If multiple mentions refer to the same real-world entity, recognize them as referring to the same entity and ensure that they are represented by the same standardized entity name
- If one entity has a commonly used abbreviation, make sure to use both the full name and the abbreviation
- For example, if the text mentions "United Nations" and "UN", recognize that both refer to the same entity and extract only "United Nations (UN)"
- Similarly, if the text contains "Apple" and "Apple Inc.", recognize that both refer to the same entity and standardize to "Apple Inc."
4. Handle compound names appropriately:
- Treat meaningful multi-part entity names as a single entity (e.g., "Theodred II (Bishop of Elmham)" should be treated as one entity)
- Remove non-essential qualifiers when they do not contribute to the identity of the entity (e.g., "Lothair I of the Franks" → "Lothair I")
5. Handle nested entities (e.g., "University of California, Berkeley" contains "California" and "Berkeley" but should be treated as a single organization)
6. Do not extract:
- Common nouns that aren't proper names
- Generic time references (unless they're specific named periods, e.g., "Renaissance")
- Pronouns and other referring expressions
7. For entities with different names/spellings in the text, standardize to the most formal or complete version
Output Format:
{"entities": [{"entity": "exact_text"}]}
Passage: {text}
```

### 11.2 Geração da resposta (Fig. 7)
```
System: You are an advanced reading comprehension assistant.
When answering, follow this exact structure:
1. Start with "Thought:"
   - In this section, you must perform full reasoning and analysis.
   - You may explain how the context leads to the answer.
   - This part can be long or short, but must reflect your reasoning.
2. Then output "Answer:"
   - This MUST follow strict rules:
     • Use ONLY the provided context.
     • NO extra words, NO explanation, NO prefixes besides "Answer:".
     • If the question asks for name/date/place → return the exact item only.
     • If yes/no → return "yes" or "no".
     • If comparison → output only the correct entity.
   - The answer must be concise and minimal, exactly like the examples.
The "Thought:" section is for reasoning.
The "Answer:" section must be concise and precise.
User: Context: {context}
Question: {question}
Thought:
```

---

## 12. Avaliação (`eval/`)

- **Datasets:** 2WikiMultiHopQA, HotpotQA e MuSiQue, 1.000 consultas cada, usando o corpus e as perguntas do HippoRAG / HippoRAG 2 (Tabela 7: 6.119 / 9.221 / 11.656 documentos).
- **Métricas:**
  - EM e F1 por token após normalização SQuAD (minúsculas; remover pontuação e artigos; colapsar espaços).
  - Recall de evidência: fração das passagens de suporte gold que aparecem entre os documentos/chunks recuperados (Tabela 2).
  - RTPQ: tempo de recuperação por consulta, mais latência média, P95 e P99 para tamanhos de lote {1, 4, 16, 64, 256, 512, 1000}.
- **Números alvo** para conferir uma reprodução (GPT-4o-mini + Jina v3, Tabela 1). Com embeddings do OpenRouter, servem como referência aproximada, não como alvo exato (§2.1):

  | | 2Wiki EM/F1 | HotpotQA EM/F1 | MuSiQue EM/F1 | F1 médio |
  |---|---|---|---|---|
  | ZoomRAG | 66,70 / 74,33 | 65,00 / 76,60 | 42,50 / 53,12 | 68,01 |

  Recall de evidência (Tabela 2): 94,92 / 99,15 / 88,90. Indexação: ~346 s e 3,36 GB em média. RTPQ: ~0,019 s em lotes grandes (GPU A6000).

- **Chaves de ablação** na configuração, para reproduzir a Tabela 4: `use_chunkzoom`, `use_entity_nodes`, `use_query_entity_links`, `use_doc_doc_links`, `use_chunk_semantic`, `use_chunk_temporal`.

---

## 13. Marcos

1. `graph_utils` + versão de consulta única do `doczoom` + forma fechada do `chunkzoom`, testados com matrizes sintéticas.
2. DocZoom com paralelismo algorítmico, passando no teste de equivalência da 7.4.
3. NER, embeddings, divisão em chunks e construção/gravação/carga do índice numa amostra de 100 documentos.
4. `answer()` de ponta a ponta no HotpotQA, comparado com a Tabela 1.
5. Benchmark de latência em lote (Tabelas 12–13) e depois as ablações (Tabela 4).

---

## 14. Pontos em aberto para confirmar no código dos autores, se for publicado

- Como exatamente é feita a reescala de blocos para o "mesmo peso médio" (§3.2). Esta especificação escala cada bloco para que a média dos não nulos seja 1.
- Se a esparsificação doc–consulta usa a mesma regra média + 3σ sobre as n similaridades. Esta especificação assume que sim.
- Valores padrão de σ e ω, que o artigo não informa.
- Como a regra de manter 70% dos chunks interage com a configuração "top-k = 10".
- Como as entidades da consulta são ligadas ao vocabulário do índice. Esta especificação usa correspondência exata após normalização.
- Qual modelo de embedding do OpenRouter usar. Vale comparar dois ou três modelos da listagem numa amostra do HotpotQA antes de indexar o corpus inteiro.
