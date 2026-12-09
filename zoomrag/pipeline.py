"""API do pipeline ZoomRAG (§10): retrieve, retrieve_batch, answer, answer_batch."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .chunkzoom import build_local_graph, chunkzoom_solve, select_chunks
from .config import ZoomRAGConfig
from .doczoom import doczoom_batch, top_docs
from .embed import Embedder
from .generate import build_context, generate_answer_raw, parse_answer
from .graph_utils import rescale_nonzero_mean, sparsify_rows
from .index import Document, ZoomRAGIndex, build_index, load_index
from .llm import LLMClient
from .ner import normalize_entity, run_ner


@dataclass
class RetrievalResult:
    query: str
    docs: list[tuple[int, float]]  # (doc_idx, score)
    chunks: list[tuple[int, float]]  # (chunk_idx global, score)
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Answer:
    query: str
    answer: str
    retrieval: RetrievalResult
    raw: str = ""


class ZoomRAG:
    def __init__(self, index: ZoomRAGIndex, cfg: ZoomRAGConfig, llm: LLMClient, embedder: Embedder):
        self.index = index
        self.cfg = cfg
        self.llm = llm
        self.embedder = embedder
        self._match_keys = {
            idx: _match_key(key) for key, idx in index.entity_vocab.items()
        }

    @classmethod
    def build(
        cls,
        corpus: list[Document],
        cfg: ZoomRAGConfig,
        llm: LLMClient,
        embedder: Embedder,
        out_dir: Path,
    ) -> "ZoomRAG":
        index = build_index(corpus, cfg, llm, embedder, Path(out_dir))
        return cls(index, cfg, llm, embedder)

    @classmethod
    def load(cls, index_dir: Path, llm: LLMClient, embedder: Embedder, cfg: ZoomRAGConfig | None = None) -> "ZoomRAG":
        index = load_index(Path(index_dir), cfg)
        return cls(index, index.cfg, llm, embedder)

    def add_documents(self, docs: list[Document]) -> None:
        from .index import add_documents

        add_documents(self.index, docs, self.llm, self.embedder)
        self._match_keys = {
            idx: _match_key(key) for key, idx in self.index.entity_vocab.items()
        }

    # ------------------------------------------------------------------ online

    def _query_state(self, queries: list[str]) -> tuple[sp.csr_matrix, dict]:
        """Pré-processamento das consultas (§6): NER paralelo, embeddings do
        lote e vetores de ligações H (k×(n+m)). Devolve também os tempos e as
        entidades de consulta casadas no vocabulário do índice."""
        cfg = self.cfg
        timings = {"ner_s": 0.0, "embed_s": 0.0, "links_s": 0.0}
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=cfg.llm_max_concurrency) as pool:
            ner_lists = list(pool.map(lambda q: run_ner(self.llm, q, cfg.ner_model), queries))
        timings["ner_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        q_emb = self.embedder.embed([cfg.query_prefix + q for q in queries])
        timings["embed_s"] = time.perf_counter() - t0

        n = self.index.n_docs
        H = sp.lil_matrix((len(queries), self.index.M.shape[0]))
        query_entities: list[list[int]] = []
        t0 = time.perf_counter()
        for i, q in enumerate(queries):
            # Parte dos docs: exp(cos), esparsificada (média + 3σ) e reescalada (§6.3).
            sims = np.exp(q_emb[i] @ self.index.doc_emb.T)[None, :]
            row = sparsify_rows(sims, cfg.sparsify_std_mult)[0]
            nz = np.nonzero(row)[0]
            if nz.size:
                row = rescale_nonzero_mean(row)
                for j in nz:
                    H[i, j] = row[j]
            # Parte das entidades: 1 para cada entidade da consulta encontrada (§6.3).
            ents: list[int] = []
            if cfg.use_entity_nodes and cfg.use_query_entity_links:
                for surface in ner_lists[i]:
                    key = normalize_entity(surface)
                    eid = self.index.entity_vocab.get(key)
                    if eid is not None:
                        ents.append(eid)
                for eid in dict.fromkeys(ents):  # dedup preservando ordem
                    H[i, n + eid] = 1.0
            query_entities.append(ents)
        timings["links_s"] = time.perf_counter() - t0
        return H.tocsr(), {**timings, "query_entities": query_entities}

    # ---------------------------------------------------------------- retrieve

    def retrieve(self, query: str) -> RetrievalResult:
        return self.retrieve_batch([query])[0]

    def retrieve_batch(self, queries: list[str]) -> list[RetrievalResult]:
        """DocZoom com paralelismo algorítmico + ChunkZoom por consulta (§10)."""
        if not queries:
            return []
        cfg = self.cfg
        H, pre = self._query_state(queries)
        k = len(queries)

        t0 = time.perf_counter()
        _, R = doczoom_batch(self.index.M, self.index.colsum_M, H, cfg.alpha, cfg.num_iters)
        walk_s = time.perf_counter() - t0

        doc_idx, doc_scores = top_docs(R, self.index.n_docs, cfg.top_k_docs)

        def stage(args):
            i, d_idx, d_scores = args
            t0 = time.perf_counter()
            chunk_global, entity_scores, chunk_emb, chunk_doc, chunk_pos, chunk_ents = (
                self._gather_local(d_idx.tolist(), R[i])
            )
            t_gather = time.perf_counter() - t0

            t0 = time.perf_counter()
            if cfg.use_chunkzoom and chunk_global:
                g = build_local_graph(chunk_emb, chunk_doc, chunk_pos, chunk_ents, entity_scores, cfg)
                y = chunkzoom_solve(g, cfg)
                sel = select_chunks(y, g, cfg)
                out = [(chunk_global[loc], float(score)) for loc, score in zip(sel.indices, sel.scores)]
            else:
                # Sem ChunkZoom: todos os chunks dos top-K docs, ordenados por (doc rank, pos).
                out = [(idx, 0.0) for idx in chunk_global]
            walk_local_s = time.perf_counter() - t0
            timings = {
                "ner_s": pre["ner_s"] / k,
                "embed_s": pre["embed_s"] / k,
                "links_s": pre["links_s"] / k,
                "global_walk_s": walk_s / k,
                "local_graph_s": t_gather,
                "local_walk_s": walk_local_s,
            }
            return out, timings

        with ThreadPoolExecutor(max_workers=cfg.llm_max_concurrency) as pool:
            staged = list(pool.map(stage, [(i, doc_idx[i], doc_scores[i]) for i in range(len(queries))]))

        results = []
        for q, (chunks, timings), d_idx, d_scores in zip(queries, staged, doc_idx, doc_scores):
            docs = [(int(j), float(s)) for j, s in zip(d_idx, d_scores)]
            results.append(RetrievalResult(query=q, docs=docs, chunks=chunks, timings=timings))
        return results

    def _gather_local(self, doc_indices: list[int], r_row: np.ndarray):
        """Reúne os chunks dos top-K docs e os scores de entidade do DocZoom (§7.3)."""
        n = self.index.n_docs
        wanted = set(doc_indices)
        rank = {d: r for r, d in enumerate(doc_indices)}
        chunk_global: list[int] = []
        chunk_doc: list[int] = []
        chunk_pos: list[int] = []
        chunk_ents: list[set[int]] = []
        for c_idx, c in enumerate(self.index.chunks):
            if c["doc_idx"] in wanted:
                chunk_global.append(c_idx)
                chunk_doc.append(rank[c["doc_idx"]])
                chunk_pos.append(c["pos"])
                chunk_ents.append(set(c["entity_ids"]))
        chunk_emb = (
            self.index.chunk_emb[chunk_global]
            if chunk_global
            else np.zeros((0, self.index.chunk_emb.shape[1] if self.index.chunk_emb.size else 0))
        )
        entity_scores: dict[int, float] = {}
        if self.cfg.use_entity_nodes:
            for eid in {e for ents in chunk_ents for e in ents}:
                entity_scores[eid] = float(r_row[n + eid])
        return chunk_global, entity_scores, chunk_emb, chunk_doc, chunk_pos, chunk_ents

    # ----------------------------------------------------------------- answer

    def answer(self, query: str) -> Answer:
        return self.answer_batch([query])[0]

    def answer_batch(self, queries: list[str]) -> list[Answer]:
        retrievals = self.retrieve_batch(queries)

        def gen(args):
            q, r = args
            texts = [self.index.chunks[c_idx]["text"] for c_idx, _ in r.chunks]
            # Títulos: título do doc de cada chunk (§9).
            titles = [self.index.docs[self.index.chunks[c_idx]["doc_idx"]].title for c_idx, _ in r.chunks]
            context = build_context(texts, titles)
            return generate_answer_raw(self.llm, q, context, self.cfg.answer_model)

        with ThreadPoolExecutor(max_workers=self.cfg.llm_max_concurrency) as pool:
            raws = list(pool.map(gen, list(zip(queries, retrievals))))
        return [
            Answer(query=q, answer=parse_answer(raw), retrieval=r, raw=raw)
            for q, raw, r in zip(queries, raws, retrievals)
        ]


def _match_key(key: str) -> str:
    from .ner import normalize_text_for_matching

    return normalize_text_for_matching(key)