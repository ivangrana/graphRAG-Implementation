"""ChunkZoom: grafo local e passeio fino em forma fechada (Eqs. 4, 5, 10)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ZoomRAGConfig
from .graph_utils import col_normalize, rescale_nonzero_mean


@dataclass
class LocalGraph:
    B_norm: np.ndarray  # B̃ ((l+h)×(l+h)), normalizada por coluna
    y0: np.ndarray  # distribuição inicial (§8.2)
    l: int  # número de chunks
    h: int  # número de entidades
    entity_ids: list[int]  # ids globais das h entidades, na ordem das colunas


def build_local_graph(
    chunk_emb: np.ndarray,
    chunk_doc: list[int],
    chunk_pos: list[int],
    chunk_entities: list[set[int]],
    entity_scores: dict[int, float],
    cfg: ZoomRAGConfig,
) -> LocalGraph:
    """Monta o grafo local da Eq. 4 (§8.1) e a distribuição inicial y(0) (§8.2).

    entity_scores: score de DocZoom (R[:, n:]) por id global de entidade.
    """
    l = len(chunk_doc)
    ent_ids = sorted({e for ents in chunk_entities for e in ents})
    ent_local = {e: i for i, e in enumerate(ent_ids)}
    h = len(ent_ids)

    Bce = np.zeros((l, h))
    for i, ents in enumerate(chunk_entities):
        for e in ents:
            Bce[i, ent_local[e]] = 1.0

    if cfg.use_chunk_temporal and l > 0:
        pos = np.asarray(chunk_pos, dtype=float)
        dp = pos[:, None] - pos[None, :]
        docs = np.asarray(chunk_doc)
        same = docs[:, None] == docs[None, :]
        Bt = np.exp(-(dp**2) / (2.0 * cfg.sigma**2)) * same
        np.fill_diagonal(Bt, 0.0)  # sem autolaços em chunks [DECISÃO]
        Bt_n, _ = col_normalize(Bt)
    else:
        Bt_n = np.zeros((l, l))

    if cfg.use_chunk_semantic and l > 0:
        cos = chunk_emb @ chunk_emb.T  # embeddings L2-normalizados
        Bs = np.exp(cos)
        np.fill_diagonal(Bs, 0.0)  # sem autolaços em chunks [DECISÃO]
        Bs_n, _ = col_normalize(Bs)
    else:
        Bs_n = np.zeros((l, l))

    Bcc = cfg.omega * Bt_n + (1.0 - cfg.omega) * Bs_n

    B = np.zeros((l + h, l + h))
    B[:l, :l] = rescale_nonzero_mean(Bcc)
    B[:l, l:] = rescale_nonzero_mean(Bce)
    B[l:, :l] = rescale_nonzero_mean(Bce.T)
    B_norm, _ = col_normalize(B)

    y0 = np.zeros(l + h)
    for j, e in enumerate(ent_ids):
        y0[l + j] = entity_scores.get(e, 0.0)
    total = y0.sum()
    if total > 0:
        y0 /= total
    elif l > 0:
        y0[:l] = 1.0 / l

    return LocalGraph(B_norm=B_norm, y0=y0, l=l, h=h, entity_ids=ent_ids)


def chunkzoom_solve(g: LocalGraph, cfg: ZoomRAGConfig, num_iters: int = 200) -> np.ndarray:
    """Resolve o passeio fino (§8.3).

    closed_form (Eq. 10, padrão): y = β·solve(I - (1-β)·B̃, y0).
    iterative (Eq. 5): y(t) = β·y0 + (1-β)·B̃·y(t-1), por num_iters passos.
    """
    size = g.l + g.h
    if size == 0:
        return np.zeros(0)
    if cfg.chunk_solver == "closed_form":
        A = np.eye(size) - (1.0 - cfg.beta) * g.B_norm
        return cfg.beta * np.linalg.solve(A, g.y0)
    y = g.y0.copy()
    for _ in range(num_iters):
        y = cfg.beta * g.y0 + (1.0 - cfg.beta) * (g.B_norm @ y)
    return y


@dataclass
class ChunkSelection:
    indices: list[int]  # índices locais dos chunks, do maior para o menor score
    scores: np.ndarray


def select_chunks(y: np.ndarray, g: LocalGraph, cfg: ZoomRAGConfig) -> ChunkSelection:
    """§8.4: mantém ceil(keep_ratio·l) chunks, ordenados por score desc."""
    if g.l == 0:
        return ChunkSelection([], np.zeros(0))
    order = np.argsort(-y[:g.l])
    keep = int(np.ceil(cfg.chunk_keep_ratio * g.l))
    if cfg.max_chunks is not None:
        keep = min(keep, cfg.max_chunks)
    keep = max(1, min(keep, g.l))
    order = order[:keep]
    return ChunkSelection(indices=[int(i) for i in order], scores=y[:g.l][order])
