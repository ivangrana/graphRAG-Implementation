"""DocZoom: passeio aleatório grosso com reinício (Eqs. 1, 3, 6–9).

- Versão de referência para uma consulta (§7.1): serve de oráculo de teste.
- Versão em lote com paralelismo algorítmico (§7.2): uma única cópia de M
  compartilhada por todo o lote; o estado de cada consulta fica separado.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .graph_utils import col_normalize


def doczoom_single(
    M: sp.csr_matrix,
    H: np.ndarray,
    alpha: float,
    num_iters: int,
) -> np.ndarray:
    """Versão de referência para uma consulta (§7.1).

    H: vetor (n+m,) com as ligações da consulta (parte docs + parte entidades).
    Retorna r de tamanho 1+n+m; índice 0 é o nó da consulta.
    """
    H = np.asarray(H, dtype=float).ravel()
    s = M.shape[0]
    Hm = sp.csr_matrix(H[None, :])
    # Eq. 1: consulta sem autolaço; linhas são destinos e colunas são origens.
    A = sp.bmat([[None, Hm], [Hm.T, M]], format="csr")
    A_norm, _ = col_normalize(A)
    r = np.zeros(1 + s)
    r[0] = 1.0
    r0 = r.copy()
    for _ in range(num_iters):
        # Eq. 3: r(t) = (1-alpha)·Ã·r(t-1) + alpha·r(0)
        r = (1.0 - alpha) * (A_norm @ r) + alpha * r0
    return r


def doczoom_batch(
    M: sp.csr_matrix,
    colsum_M: np.ndarray,
    H: sp.csr_matrix,
    alpha: float,
    num_iters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Versão em lote com paralelismo algorítmico (§7.2, Eqs. 6–9).

    M e colsum_M são compartilhados por todo o lote; H é (k×(n+m)), uma
    linha esparsa por consulta. Retorna (rq, R):
      rq: (k,) massa no próprio nó da consulta de cada consulta;
      R:  (k×(n+m)) massa em docs (colunas 0..n-1) e entidades (n..n+m-1).
    """
    k, s = H.shape
    if M.shape[0] != s:
        raise ValueError(f"M tem {M.shape[0]} nós mas H tem {s} colunas")
    colsum = np.asarray(colsum_M, dtype=float).ravel()
    Hc = H.tocsr()
    Hc.sort_indices()
    Hcoo = Hc.tocoo()

    # denom = H + colsum_M: só as entradas não nulas de H variam por consulta.
    denom = np.tile(colsum, (k, 1))
    denom[Hcoo.row, Hcoo.col] += Hcoo.data

    # Hn = H̃ (normalizada por linha); linhas zeradas ficam zeradas.
    row_sums = np.asarray(Hc.sum(axis=1)).ravel()
    Hn = np.zeros((k, s))
    nz_rows = row_sums > 0
    if nz_rows.any():
        Hn[nz_rows] = Hc[nz_rows].toarray() / row_sums[nz_rows, None]

    # r(0): toda a massa no nó da consulta.
    rq = np.ones(k)
    R = np.zeros((k, s))
    rq0 = rq.copy()
    R0 = R.copy()

    pos_col_ok = colsum > 0
    for _ in range(num_iters):
        # z_ij = r_j / (H_ij + colsum_M[j]); 0/0 = 0.
        Z = np.zeros((k, s))
        Z[:, pos_col_ok] = R[:, pos_col_ok] / colsum[None, pos_col_ok]
        Z[Hcoo.row, Hcoo.col] = R[Hcoo.row, Hcoo.col] / denom[Hcoo.row, Hcoo.col]

        # Eq. 9: atualização do nó da consulta e dos nós u.
        rq_new = np.asarray(Hc.multiply(Z).sum(axis=1)).ravel()
        # M não é simétrica: implementar M @ Z.T exatamente como derivado.
        R_new = Hn * rq[:, None] + (M @ Z.T).T

        # Reinício (R_final, §3.3): r(0) tem massa 1 na consulta, 0 no resto.
        rq = (1.0 - alpha) * rq_new + alpha * rq0
        R = (1.0 - alpha) * R_new + alpha * R0
    return rq, R


def top_docs(R: np.ndarray, n_docs: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """§7.3: os K índices de documento com maior massa em R[:, :n]."""
    n_docs = min(n_docs, R.shape[1])
    k = min(k, n_docs)
    idx = np.argpartition(-R[:, :n_docs], k - 1, axis=1)[:, :k]
    scores = np.take_along_axis(R[:, :n_docs], idx, axis=1)
    order = np.argsort(-scores, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(scores, order, axis=1)
