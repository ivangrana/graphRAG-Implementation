"""Esparsificação, reescala de blocos e normalização por coluna (§3.1, §3.2)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def sparsify_rows(mat: np.ndarray, std_mult: float) -> np.ndarray:
    """Mantém, por linha, as entradas > média + std_mult·desvio (§3.1).

    A média e o desvio são calculados sobre todas as entradas da linha;
    a diagonal (quando relevante) já deve vir zerada pelo chamador.
    """
    if mat.shape[1] == 0:
        return mat.copy()
    mean = mat.mean(axis=1, keepdims=True)
    std = mat.std(axis=1, keepdims=True)
    thresh = mean + std_mult * std
    return np.where(mat > thresh, mat, 0.0)


def rescale_nonzero_mean(mat: np.ndarray | sp.spmatrix) -> np.ndarray | sp.spmatrix:
    """Escala a matriz/bloco para que a média das entradas não nulas seja 1.0 (§3.2)."""
    if sp.issparse(mat):
        if mat.data.size == 0:
            return mat
        return (mat * (1.0 / mat.data.mean())).tocsr()
    nz = mat[mat != 0]
    if nz.size == 0:
        return mat.copy()
    return mat * (1.0 / nz.mean())


def col_normalize(
    mat: np.ndarray | sp.spmatrix,
) -> tuple[np.ndarray | sp.spmatrix, np.ndarray]:
    """Normaliza cada coluna pela soma (Ã da Eq. 1).

    Colunas de soma zero ficam zeradas (§7.1: massa vaza, sem renormalizar).
    Retorna (matriz normalizada, soma original das colunas).
    """
    if sp.issparse(mat):
        colsum = np.asarray(mat.sum(axis=0)).ravel()
        inv = np.zeros_like(colsum)
        nz = colsum > 0
        inv[nz] = 1.0 / colsum[nz]
        # escala por COLUNA: mat @ diag(inv)
        return (mat @ sp.diags(inv)).tocsr(), colsum
    mat = np.asarray(mat, dtype=float)
    colsum = mat.sum(axis=0)
    inv = np.zeros_like(colsum)
    nz = colsum > 0
    inv[nz] = 1.0 / colsum[nz]
    return mat * inv[None, :], colsum
