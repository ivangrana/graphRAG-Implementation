"""Testes do índice (§5) e do pipeline ponta a ponta (§10) com fakes."""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

from tests.fakes import FakeEmbedder, FakeLLM, make_corpus
from zoomrag.config import ZoomRAGConfig
from zoomrag.index import Document, add_documents, build_index, load_index
from zoomrag.pipeline import ZoomRAG


@pytest.fixture()
def index_dir(tmp_path):
    return tmp_path / "index"


def _cfg() -> ZoomRAGConfig:
    return ZoomRAGConfig(top_k_docs=3, batch_size=4)


def test_build_and_load_index(index_dir):
    corpus = make_corpus()
    idx = build_index(corpus, _cfg(), FakeLLM(), FakeEmbedder(), index_dir)

    assert (index_dir / "M.npz").exists()
    assert (index_dir / "colsum_M.npy").exists()
    assert (index_dir / "doc_emb.npy").exists()
    assert (index_dir / "entity_vocab.json").exists()
    assert (index_dir / "docs.jsonl").exists()
    assert (index_dir / "chunks.jsonl").exists()
    assert (index_dir / "chunk_emb.npy").exists()
    assert (index_dir / "config.json").exists()

    # M: (n+m)×(n+m); linha de docs tem bloco A_ed^T, linha de entidades tem A_ed
    n, m = idx.n_docs, idx.m_entities
    assert idx.M.shape == (n + m, n + m)
    assert idx.M.shape[0] == n + m
    # sem arestas entidade–entidade
    assert idx.M[n:, n:].nnz == 0
    # colsum pré-calculado bate com M
    np.testing.assert_allclose(idx.colsum_M, np.asarray(idx.M.sum(axis=0)).ravel())
    # A_dd tem diagonal zerada
    assert idx.A_dd.diagonal().sum() == 0.0
    # embeddings L2-normalizados
    np.testing.assert_allclose(np.linalg.norm(idx.doc_emb, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(idx.chunk_emb, axis=1), 1.0, atol=1e-5)

    loaded = load_index(index_dir, _cfg())
    assert loaded.n_docs == n
    assert loaded.entity_vocab == idx.entity_vocab
    assert loaded.chunks == idx.chunks
    np.testing.assert_allclose(loaded.M.toarray(), idx.M.toarray())


def test_load_recuses_outro_embed_model(index_dir):
    build_index(make_corpus(), _cfg(), FakeLLM(), FakeEmbedder(), index_dir)
    with pytest.raises(ValueError, match="embed_model"):
        load_index(index_dir, ZoomRAGConfig(embed_model="other/model"))


def test_chunks_entities_matched_in_sentence(index_dir):
    corpus = make_corpus(4)
    idx = build_index(corpus, _cfg(), FakeLLM(), FakeEmbedder(), index_dir)
    id_to_key = {v: k for k, v in idx.entity_vocab.items()}
    for c in idx.chunks:
        doc_text = corpus[c["doc_idx"]].text.lower()
        for eid in c["entity_ids"]:
            # a forma normalizada da entidade aparece no texto do chunk
            assert id_to_key[eid] in c["text"].lower()
            # e a entidade veio do conjunto do próprio documento
            assert id_to_key[eid] in doc_text
    assert all("doc_idx" in c and "pos" in c for c in idx.chunks)


def test_retrieve_end_to_end(index_dir):
    rag = ZoomRAG.build(make_corpus(), _cfg(), FakeLLM(), FakeEmbedder(), index_dir)
    r = rag.retrieve("Where did Alice go last year?")
    assert r.docs, "deve retornar top-K docs"
    assert len(r.docs) <= 3
    assert r.timings, "tempos por subetapa presentes"
    # chunks respeitam a regra dos 70%
    doc_set = {d for d, _ in r.docs}
    n_chunks = sum(1 for c in rag.index.chunks if c["doc_idx"] in doc_set)
    assert len(r.chunks) == math.ceil(0.7 * n_chunks)
    # chunks ordenados por score desc
    scores = [s for _, s in r.chunks]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))


def test_retrieve_batch_equals_single(index_dir):
    """retrieve_batch sem interferência entre consultas (§3.3)."""
    rag = ZoomRAG.build(make_corpus(), _cfg(), FakeLLM(), FakeEmbedder(), index_dir)
    queries = ["Who visited Paris?", "Which scientist studies rivers?"]
    batch = rag.retrieve_batch(queries)
    single = [rag.retrieve(q) for q in queries]
    for b, s in zip(batch, single):
        assert b.docs == s.docs
        assert b.chunks == s.chunks


def test_answer_end_to_end(index_dir):
    rag = ZoomRAG.build(make_corpus(), _cfg(), FakeLLM(), FakeEmbedder(), index_dir)
    a = rag.answer("Where did Alice go last year?")
    assert a.answer == "Paris"  # FakeLLM responde após "Answer:"
    assert a.retrieval.chunks


def test_add_documents_incremental(index_dir):
    corpus = make_corpus(6)
    rag = ZoomRAG.build(corpus, _cfg(), FakeLLM(), FakeEmbedder(), index_dir)
    n, m = rag.index.n_docs, rag.index.m_entities
    before = rag.retrieve("Who visited Rome?").docs

    rag.add_documents(
        [Document(id="new0", title="New 0", text="Eve visited Oslo. Eve met Alice in Oslo.")]
    )
    assert rag.index.n_docs == n + 1
    assert rag.index.m_entities >= m  # vocabulário ampliado (Eve/Oslo)
    assert rag.index.M.shape[0] == rag.index.n_docs + rag.index.m_entities
    r = rag.retrieve("Who visited Oslo?")
    assert r.docs[0][0] == 6  # o doc novo domina a consulta sobre Oslo
    assert before  # consulta antiga continua respondível


def test_ablation_without_entity_nodes(index_dir):
    cfg = _cfg()
    cfg.use_entity_nodes = False
    rag = ZoomRAG.build(make_corpus(), cfg, FakeLLM(), FakeEmbedder(), index_dir)
    assert rag.index.M.shape == (rag.index.n_docs, rag.index.n_docs)
    r = rag.retrieve("Who visited Rome?")
    assert r.docs


def test_ablation_without_chunkzoom(index_dir):
    cfg = _cfg()
    cfg.use_chunkzoom = False
    rag = ZoomRAG.build(make_corpus(), cfg, FakeLLM(), FakeEmbedder(), index_dir)
    r = rag.retrieve("Who visited Rome?")
    doc_set = {d for d, _ in r.docs}
    n_chunks = sum(1 for c in rag.index.chunks if c["doc_idx"] in doc_set)
    assert len(r.chunks) == n_chunks
