"""Testes de aceitação do DocZoom (§7.4) e do grafo global da Eq. 6."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from zoomrag.doczoom import doczoom_batch, doczoom_single, top_docs
from zoomrag.graph_utils import col_normalize, rescale_nonzero_mean, sparsify_rows


def make_global_graph(n=50, m=80, seed=0):
    """Monta M da Eq. 6 como no índice: A_dd esparsificada por linha, A_ed binária."""
    r = np.random.default_rng(seed)
    P = r.normal(size=(n, 8))
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    A_dd = np.exp(P @ P.T)
    np.fill_diagonal(A_dd, 0.0)
    A_dd = rescale_nonzero_mean(sp.csr_matrix(sparsify_rows(A_dd, 3.0))).tocsr()

    rows, cols = [], []
    for i in range(n):
        for e in r.choice(m, size=3, replace=False):
            rows.append(e)
            cols.append(i)
    A_ed = rescale_nonzero_mean(
        sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, n))
    ).tocsr()

    M = sp.bmat([[A_dd, A_ed.T], [A_ed, None]], format="csr")
    colsum = np.asarray(M.sum(axis=0)).ravel()
    return M, colsum


def make_links(M, colsum, k, seed=1):
    r = np.random.default_rng(seed)
    s = M.shape[0]
    dense = np.exp(r.normal(size=(k, s)))
    dense = sparsify_rows(dense, 3.0)
    return sp.csr_matrix(dense)


def test_batch_matches_single_query():
    """§7.4: R em lote == r[1:] da versão de consulta única, atol=1e-10."""
    n, m, k = 50, 80, 8
    M, colsum = make_global_graph(n, m)
    H = make_links(M, colsum, k)
    rq, R = doczoom_batch(M, colsum, H, alpha=0.8, num_iters=5)
    for i in range(k):
        r = doczoom_single(M, H[i].toarray().ravel(), alpha=0.8, num_iters=5)
        np.testing.assert_allclose(r[0], rq[i], atol=1e-10)
        np.testing.assert_allclose(r[1:], R[i], atol=1e-10)


def test_batch_isolates_queries():
    """Consultas com ligações distintas não interferem umas nas outras."""
    n, m = 30, 20
    M, colsum = make_global_graph(n, m, seed=3)
    H1 = make_links(M, colsum, 1, seed=10)
    H2 = make_links(M, colsum, 1, seed=11)
    H = sp.vstack([H1, H2], format="csr")
    rq, R = doczoom_batch(M, colsum, H, alpha=0.8, num_iters=5)
    rq1, R1 = doczoom_batch(M, colsum, H1, alpha=0.8, num_iters=5)
    rq2, R2 = doczoom_batch(M, colsum, H2, alpha=0.8, num_iters=5)
    np.testing.assert_allclose(R[0], R1[0], atol=1e-12)
    np.testing.assert_allclose(R[1], R2[0], atol=1e-12)


def test_coupled_baseline_differs():
    """Baseline acoplada (todas as consultas numa única matriz) dá resultados
    diferentes — reproduz a falha do Apêndice H."""
    n, m, k = 30, 20, 4
    M, colsum = make_global_graph(n, m, seed=3)
    H = make_links(M, colsum, k, seed=5)

    # Acoplada: k nós de consulta reiniciando uniformemente numa matriz só.
    A = sp.bmat([[sp.csr_matrix((k, k)), H], [H.T, M]], format="csr")
    A_norm, _ = col_normalize(A)
    r0 = np.zeros(k + n + m)
    r0[:k] = 1.0 / k
    r = r0.copy()
    for _ in range(5):
        r = 0.2 * (A_norm @ r) + 0.8 * r0

    _, R = doczoom_batch(M, colsum, H, alpha=0.8, num_iters=5)
    assert not np.allclose(r[k:], R.sum(axis=0), atol=1e-6)


def test_zero_column_mass_leaks():
    """Colunas sem saída ficam zeradas e r não soma 1 (§7.1, [DECISÃO])."""
    n, m = 5, 3
    A_dd = sp.csr_matrix((n, n))
    A_ed = sp.csr_matrix(([1.0, 1.0], ([0, 1], [0, 1])), shape=(m, n))
    M = sp.bmat([[A_dd, A_ed.T], [A_ed, None]], format="csr")
    colsum = np.asarray(M.sum(axis=0)).ravel()
    H = sp.lil_matrix((1, n + m))
    H[0, 0] = 1.0  # só liga ao doc 0
    rq, R = doczoom_batch(M, colsum, H, alpha=0.8, num_iters=5)
    total = rq[0] + R[0].sum()
    assert total < 1.0 + 1e-9
    # docs 2..4 não recebem massa
    assert R[0, 2:5].sum() == 0.0


def test_top_docs_ranking():
    R = np.array([[0.1, 0.5, 0.3, 0.05]])
    idx, scores = top_docs(R, n_docs=4, k=2)
    np.testing.assert_array_equal(idx, [[1, 2]])
    np.testing.assert_allclose(scores, [[0.5, 0.3]])


@pytest.mark.parametrize("alpha,iters", [(0.8, 5), (0.5, 3)])
def test_batch_single_parametrized(alpha, iters):
    n, m, k = 20, 15, 3
    M, colsum = make_global_graph(n, m, seed=7)
    H = make_links(M, colsum, k, seed=8)
    rq, R = doczoom_batch(M, colsum, H, alpha=alpha, num_iters=iters)
    for i in range(k):
        r = doczoom_single(M, H[i].toarray().ravel(), alpha=alpha, num_iters=iters)
        np.testing.assert_allclose(r[1:], R[i], atol=1e-10)
