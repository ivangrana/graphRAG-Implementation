"""Testes de aceitação do ChunkZoom (§8.5) e do graph_utils."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from zoomrag.chunkzoom import build_local_graph, chunkzoom_solve, select_chunks
from zoomrag.config import ZoomRAGConfig
from zoomrag.graph_utils import col_normalize, rescale_nonzero_mean, sparsify_rows


def _make_inputs(l=12, h=5, d=8, seed=0):
    r = np.random.default_rng(seed)
    E = r.normal(size=(l, d))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    chunk_doc = [i // 4 for i in range(l)]
    chunk_pos = list(range(l))
    chunk_entities = [{(i + j) % h for j in range(2)} for i in range(l)]
    entity_scores = {e: float(r.random()) for e in range(h)}
    return E, chunk_doc, chunk_pos, chunk_entities, entity_scores


def test_iterative_matches_closed_form():
    cfg = ZoomRAGConfig(chunk_solver="iterative")
    g = build_local_graph(*_make_inputs(), cfg)
    y_iter = chunkzoom_solve(g, cfg, num_iters=2000)
    cfg_cf = ZoomRAGConfig(chunk_solver="closed_form")
    y_cf = chunkzoom_solve(g, cfg_cf)
    np.testing.assert_allclose(y_iter, y_cf, atol=1e-8)


def test_closed_form_nonnegative_and_ranking_stable():
    g = build_local_graph(*_make_inputs(seed=1), ZoomRAGConfig())
    y = chunkzoom_solve(g, ZoomRAGConfig())
    assert (y >= -1e-12).all()
    sel1 = select_chunks(y, g, ZoomRAGConfig())
    sel2 = select_chunks(y, g, ZoomRAGConfig())
    assert sel1.indices == sel2.indices
    assert len(sel1.indices) == int(np.ceil(0.7 * g.l))
    assert sorted(sel1.indices) == list(range(g.l)) or len(set(sel1.indices)) == len(sel1.indices)
    # ordenado do maior para o menor
    assert (np.diff(sel1.scores) <= 1e-12).all()


def test_y0_uniform_fallback_when_no_entity_scores():
    E, chunk_doc, chunk_pos, chunk_entities, _ = _make_inputs()
    g = build_local_graph(E, chunk_doc, chunk_pos, chunk_entities, {}, ZoomRAGConfig())
    assert g.y0.sum() > 0
    np.testing.assert_allclose(g.y0[: g.l], 1.0 / g.l)
    assert g.y0[g.l :].sum() == 0.0


def test_y0_uses_entity_scores():
    E, chunk_doc, chunk_pos, chunk_entities, scores = _make_inputs()
    g = build_local_graph(E, chunk_doc, chunk_pos, chunk_entities, scores, ZoomRAGConfig())
    np.testing.assert_allclose(g.y0.sum(), 1.0)
    for j, e in enumerate(g.entity_ids):
        expected = scores[e] / sum(scores[ee] for ee in g.entity_ids)
        np.testing.assert_allclose(g.y0[g.l + j], expected)


def test_no_self_loops_in_local_graph():
    E, chunk_doc, chunk_pos, chunk_entities, scores = _make_inputs(seed=2)
    cfg = ZoomRAGConfig(omega=1.0, use_chunk_semantic=False)
    g = build_local_graph(E, chunk_doc, chunk_pos, chunk_entities, scores, cfg)
    assert np.allclose(np.diag(g.B_norm), 0.0)


def test_max_chunks_cap():
    g = build_local_graph(*_make_inputs(), ZoomRAGConfig())
    y = chunkzoom_solve(g, ZoomRAGConfig())
    sel = select_chunks(y, g, ZoomRAGConfig(max_chunks=3))
    assert len(sel.indices) == 3


def test_sparsify_rows_threshold():
    # 1 valor alto + 19 baixos: só o valor alto passa média + 3σ
    row = np.full(20, 0.1)
    row[0] = 10.0
    mat = np.vstack([row, np.full(20, 0.2)])
    out = sparsify_rows(mat, 3.0)
    assert out[0, 0] == 10.0
    assert out[0, 1:].sum() == 0.0
    assert out[1].sum() == 0.0  # linha uniforme: nada passa média+3σ


def test_rescale_nonzero_mean():
    mat = np.array([[2.0, 0.0], [4.0, 0.0]])
    out = rescale_nonzero_mean(mat)
    nz = out[out != 0]
    np.testing.assert_allclose(nz.mean(), 1.0)


def test_col_normalize_zero_columns():
    mat = np.array([[1.0, 0.0], [1.0, 0.0]])
    norm, colsum = col_normalize(mat)
    np.testing.assert_allclose(norm[:, 0], [0.5, 0.5])
    assert norm[:, 1].sum() == 0.0
    np.testing.assert_allclose(colsum, [2.0, 0.0])


def test_col_normalize_sparse():
    mat = sp.csr_matrix(np.array([[1.0, 2.0], [3.0, 0.0]]))
    norm, colsum = col_normalize(mat)
    dense = norm.toarray()
    np.testing.assert_allclose(dense.sum(axis=0), [1.0, 1.0])
    np.testing.assert_allclose(colsum, [4.0, 2.0])
