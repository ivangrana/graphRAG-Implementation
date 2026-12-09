"""Construção, gravação, carga e acréscimo do índice offline (§5)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .chunking import chunk_language, split_sentences
from .config import ZoomRAGConfig
from .embed import Embedder
from .graph_utils import rescale_nonzero_mean, sparsify_rows
from .llm import LLMClient
from .ner import normalize_entity, normalize_text_for_matching, run_ner

A_DD_BLOCK = 1024  # §5.2 passo 3: blocos de linhas


@dataclass
class Document:
    id: str
    title: str
    text: str


@dataclass
class ZoomRAGIndex:
    cfg: ZoomRAGConfig
    M: sp.csr_matrix  # matriz compartilhada (Eq. 6)
    colsum_M: np.ndarray
    doc_emb: np.ndarray  # (n×d), L2-normalizado
    entity_vocab: dict[str, int]  # chave normalizada -> id
    entity_surfaces: dict[int, str]  # id -> forma de superfície mais frequente
    docs: list[Document]
    chunks: list[dict]  # {doc_id, doc_idx, pos, text, entity_ids}
    chunk_emb: np.ndarray  # (l×d), L2-normalizado
    index_dir: Path
    A_dd: sp.csr_matrix = field(default=None, repr=False)  # type: ignore[assignment]
    A_ed: sp.csr_matrix = field(default=None, repr=False)  # type: ignore[assignment]

    @property
    def n_docs(self) -> int:
        return len(self.docs)

    @property
    def m_entities(self) -> int:
        return len(self.entity_vocab)


def _safe(name: str) -> str:
    return name.replace("/", "_")


def _ner_cache_dir(index_dir: Path, cfg: ZoomRAGConfig) -> Path:
    return index_dir / "ner_cache" / _safe(cfg.ner_model)


def _ner_documents(
    corpus: list[Document], cfg: ZoomRAGConfig, llm: LLMClient, index_dir: Path
) -> list[list[str]]:
    """NER de cada documento (Fig. 6) com pool limitado e cache em disco (§5.2)."""
    cache_dir = _ner_cache_dir(index_dir, cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lang = os.getenv("ZOOMRAG_LANG", "")

    def one(doc: Document) -> list[str]:
        raw_key = (
            f"{cfg.ner_model}\x00{lang}\x00{doc.text}"
            if lang
            else f"{cfg.ner_model}\x00{doc.text}"
        )
        key = hashlib.sha256(raw_key.encode()).hexdigest()
        path = cache_dir / f"{key}.json"
        if path.exists():
            try:
                content = path.read_text(encoding="utf-8")
                if content:
                    return json.loads(content)
            except (json.JSONDecodeError, OSError):
                pass

        ents = run_ner(llm, doc.text, cfg.ner_model)

        fd, tmp_name = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(ents, tmp_file, ensure_ascii=False)
            os.replace(tmp_name, path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return ents

    with ThreadPoolExecutor(max_workers=cfg.llm_max_concurrency) as pool:
        return list(pool.map(one, corpus))


def _build_vocab(ner_lists: list[list[str]]) -> tuple[dict[str, int], dict[int, str]]:
    """Vocabulário de entidades; guarda a forma de superfície mais frequente (§5.2)."""
    counts: dict[str, dict[str, int]] = {}
    for ents in ner_lists:
        for surface in ents:
            key = normalize_entity(surface)
            if not key:
                continue
            per_key = counts.setdefault(key, {})
            per_key[surface] = per_key.get(surface, 0) + 1
    vocab: dict[str, int] = {}
    surfaces: dict[int, str] = {}
    for key, per_surface in counts.items():
        best = max(per_surface.items(), key=lambda kv: (kv[1], kv[0]))[0]
        vocab[key] = len(vocab)
        surfaces[len(vocab) - 1] = best
    return vocab, surfaces


def _doc_entity_sets(
    ner_lists: list[list[str]], vocab: dict[str, int]
) -> list[set[int]]:
    out: list[set[int]] = []
    for ents in ner_lists:
        ids = set()
        for surface in ents:
            key = normalize_entity(surface)
            if key in vocab:
                ids.add(vocab[key])
        out.append(ids)
    return out


def _doc_doc_matrix(doc_emb: np.ndarray, cfg: ZoomRAGConfig) -> sp.csr_matrix:
    """A_dd da Eq. 2: exp(cos), diagonal zerada, esparsificada por linha (§5.2)."""
    n = doc_emb.shape[0]
    if not cfg.use_doc_doc_links or n == 0:
        return sp.csr_matrix((n, n))
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for start in range(0, n, A_DD_BLOCK):
        block = np.exp(doc_emb[start : start + A_DD_BLOCK] @ doc_emb.T)
        for r_local in range(block.shape[0]):
            block[r_local, start + r_local] = 0.0
        block = sparsify_rows(block, cfg.sparsify_std_mult)
        r_idx, c_idx = np.nonzero(block)
        rows.append(r_idx + start)
        cols.append(c_idx)
        vals.append(block[r_idx, c_idx])
    if not rows:
        return sp.csr_matrix((n, n))
    A_dd = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    return rescale_nonzero_mean(A_dd).tocsr()


def _doc_entity_matrix(doc_entities: list[set[int]], n: int, m: int) -> sp.csr_matrix:
    """A_ed da Eq. 2: binária, (m×n)."""
    rows: list[int] = []
    cols: list[int] = []
    for i, ents in enumerate(doc_entities):
        for e in ents:
            rows.append(e)
            cols.append(i)
    A_ed = sp.csr_matrix(
        (np.ones(len(rows)), (np.asarray(rows, dtype=int), np.asarray(cols, dtype=int))),
        shape=(m, n),
    )
    return rescale_nonzero_mean(A_ed).tocsr()


def _assemble_m(A_dd: sp.csr_matrix, A_ed: sp.csr_matrix, cfg: ZoomRAGConfig):
    """M da Eq. 6: nós na ordem [docs 0..n-1, entidades n..n+m-1] (§5.2 passo 6)."""
    if cfg.use_entity_nodes and A_ed is not None and A_ed.shape[0] > 0:
        M = sp.bmat([[A_dd, A_ed.T], [A_ed, None]], format="csr")
    else:
        M = A_dd.tocsr()
    colsum = np.asarray(M.sum(axis=0)).ravel()
    return M, colsum


def _make_chunks(
    docs: list[Document],
    doc_entities: list[set[int]],
    entity_match_keys: dict[int, str],
    doc_offset: int = 0,
    chunk_offset: int = 0,
) -> list[dict]:
    """Chunks de sentença com as entidades do doc cuja forma normalizada
    aparece no texto normalizado da sentença (§5.2 passo 7, [DECISÃO])."""
    chunks: list[dict] = []
    for i, (doc, ents) in enumerate(zip(docs, doc_entities)):
        for pos, sent in enumerate(split_sentences(doc.text)):
            sent_norm = normalize_text_for_matching(sent)
            eids = sorted(e for e in ents if entity_match_keys[e] in sent_norm)
            chunks.append(
                {
                    "doc_id": doc.id,
                    "doc_idx": doc_offset + i,
                    "pos": pos,
                    "text": sent,
                    "entity_ids": eids,
                }
            )
    return chunks


def _entity_match_keys(entity_vocab: dict[str, int]) -> dict[int, str]:
    """Chave de casamento em texto: NFKC + minúsculas + espaços colapsados,
    sem remover pontuação das pontas (para casar substring corretamente)."""
    return {
        idx: normalize_text_for_matching(key)
        for key, idx in entity_vocab.items()
    }


def build_index(
    corpus: list[Document],
    cfg: ZoomRAGConfig,
    llm: LLMClient,
    embedder: Embedder,
    out_dir: Path,
) -> ZoomRAGIndex:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ner_lists = _ner_documents(corpus, cfg, llm, out_dir)
    entity_vocab, entity_surfaces = _build_vocab(ner_lists)
    doc_entities = _doc_entity_sets(ner_lists, entity_vocab)
    match_keys = _entity_match_keys(entity_vocab)

    doc_emb = embedder.embed([cfg.passage_prefix + d.text for d in corpus])
    n = len(corpus)
    m = len(entity_vocab)

    A_dd = _doc_doc_matrix(doc_emb, cfg)
    A_ed = _doc_entity_matrix(doc_entities, n, m)
    M, colsum_M = _assemble_m(A_dd, A_ed, cfg)

    chunks = _make_chunks(corpus, doc_entities, match_keys)
    chunk_emb = embedder.embed([cfg.passage_prefix + c["text"] for c in chunks])

    index = ZoomRAGIndex(
        cfg=cfg,
        M=M,
        colsum_M=colsum_M,
        doc_emb=doc_emb,
        entity_vocab=entity_vocab,
        entity_surfaces=entity_surfaces,
        docs=list(corpus),
        chunks=chunks,
        chunk_emb=chunk_emb,
        index_dir=out_dir,
        A_dd=A_dd,
        A_ed=A_ed,
    )
    _persist(index)
    return index


def _persist(index: ZoomRAGIndex) -> None:
    out = index.index_dir
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / "M.npz", index.M)
    sp.save_npz(out / "A_dd.npz", index.A_dd)
    sp.save_npz(out / "A_ed.npz", index.A_ed)
    np.save(out / "colsum_M.npy", index.colsum_M)
    np.save(out / "doc_emb.npy", index.doc_emb)
    np.save(out / "chunk_emb.npy", index.chunk_emb)
    (out / "entity_vocab.json").write_text(
        json.dumps(index.entity_vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "entity_surfaces.json").write_text(
        json.dumps({str(k): v for k, v in index.entity_surfaces.items()}, ensure_ascii=False),
        encoding="utf-8",
    )
    with (out / "docs.jsonl").open("w", encoding="utf-8") as f:
        for d in index.docs:
            f.write(json.dumps({"id": d.id, "title": d.title, "text": d.text}, ensure_ascii=False) + "\n")
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in index.chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    config = {**index.cfg.to_dict(), "chunk_lang": chunk_language()}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def load_index(index_dir: Path, cfg: ZoomRAGConfig | None = None) -> ZoomRAGIndex:
    """Carga do índice; recusa índice gerado com outro modelo de embedding e
    avisa quando o modelo de NER difere do usado no índice (§2.1, §2.2)."""
    index_dir = Path(index_dir)
    saved = ZoomRAGConfig.from_dict(json.loads((index_dir / "config.json").read_text(encoding="utf-8")))
    if cfg is not None and cfg.embed_model != saved.embed_model:
        raise ValueError(
            f"índice foi gerado com embed_model={saved.embed_model!r}; "
            f"recusando embed_model={cfg.embed_model!r}"
        )
    if cfg is not None and cfg.ner_model != saved.ner_model:
        warnings.warn(
            f"ner_model da consulta ({cfg.ner_model!r}) difere do usado no índice "
            f"({saved.ner_model!r}); a ligação por correspondência exata pode falhar"
        )
    effective = cfg if cfg is not None else saved

    entity_vocab = json.loads((index_dir / "entity_vocab.json").read_text(encoding="utf-8"))
    entity_vocab = {k: int(v) for k, v in entity_vocab.items()}
    surfaces_raw = json.loads((index_dir / "entity_surfaces.json").read_text(encoding="utf-8"))
    entity_surfaces = {int(k): v for k, v in surfaces_raw.items()}
    docs = [
        Document(**json.loads(line))
        for line in (index_dir / "docs.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    chunks = [
        json.loads(line)
        for line in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    M = sp.load_npz(index_dir / "M.npz").tocsr()
    A_dd = sp.load_npz(index_dir / "A_dd.npz").tocsr()
    A_ed = sp.load_npz(index_dir / "A_ed.npz").tocsr()
    return ZoomRAGIndex(
        cfg=effective,
        M=M,
        colsum_M=np.load(index_dir / "colsum_M.npy"),
        doc_emb=np.load(index_dir / "doc_emb.npy"),
        entity_vocab=entity_vocab,
        entity_surfaces=entity_surfaces,
        docs=docs,
        chunks=chunks,
        chunk_emb=np.load(index_dir / "chunk_emb.npy"),
        index_dir=index_dir,
        A_dd=A_dd,
        A_ed=A_ed,
    )


def add_documents(
    index: ZoomRAGIndex,
    docs: list[Document],
    llm: LLMClient,
    embedder: Embedder,
) -> None:
    """Acréscimo incremental (§5.3): novas linhas/colunas em A_dd e A_ed,
    vocabulário ampliado, blocos reescalados e colsum_M recalculados."""
    if not docs:
        return
    cfg = index.cfg
    n_old, m_old = index.n_docs, index.m_entities

    ner_lists = _ner_documents(docs, cfg, llm, index.index_dir)
    # Ampliar o vocabulário: entidades novas recebem ids novos; existentes são estáveis.
    match_keys = _entity_match_keys(index.entity_vocab)
    new_entities: dict[str, int] = {}
    for ents in ner_lists:
        for surface in ents:
            key = normalize_entity(surface)
            if key and key not in index.entity_vocab and key not in new_entities:
                new_entities[key] = m_old + len(new_entities)
    for key, eid in new_entities.items():
        index.entity_vocab[key] = eid
        index.entity_surfaces[eid] = key
    m = index.m_entities

    doc_entities_new = _doc_entity_sets(ner_lists, index.entity_vocab)
    new_emb = embedder.embed([cfg.passage_prefix + d.text for d in docs])
    n = n_old + len(docs)

    # A_dd: linhas dos docs novos (esparsificadas sobre todos os docs) ...
    A_dd_new_rows = sp.csr_matrix((len(docs), n))
    A_dd_old_newcols = sp.csr_matrix((n_old, len(docs)))
    if cfg.use_doc_doc_links:
        block = np.exp(new_emb @ index.doc_emb.T)
        block_full = np.hstack([block, np.exp(new_emb @ new_emb.T)])
        for r_local in range(len(docs)):
            block_full[r_local, n_old + r_local] = 0.0
            row = sparsify_rows(block_full[r_local : r_local + 1], cfg.sparsify_std_mult)
            r_idx, c_idx = np.nonzero(row)
            A_dd_new_rows[r_local, c_idx] = row[r_idx, c_idx]

        # ... e colunas dos docs novos nas linhas antigas [DECISÃO]: limiar
        # média + 3σ calculado sobre as novas entradas de cada linha antiga.
        old_block = np.exp(index.doc_emb @ new_emb.T)
        old_block = sparsify_rows(old_block, cfg.sparsify_std_mult)
        r_idx, c_idx = np.nonzero(old_block)
        A_dd_old_newcols[r_idx, c_idx] = old_block[r_idx, c_idx]

    A_dd_old = sp.hstack([index.A_dd, A_dd_old_newcols], format="csr")
    A_dd = sp.vstack([A_dd_old, A_dd_new_rows], format="csr")
    A_dd = rescale_nonzero_mean(A_dd).tocsr()

    # A_ed: colunas dos docs novos nas linhas antigas (só entidades já existentes)
    # + linhas das entidades novas.
    doc_entities_all = doc_entities_new
    old_part = [{e for e in ents if e < m_old} for ents in doc_entities_all]
    new_part = [{e - m_old for e in ents if e >= m_old} for ents in doc_entities_all]
    A_ed_old_newcols = _doc_entity_matrix(old_part, len(docs), m_old)
    A_ed_old = sp.hstack([index.A_ed, A_ed_old_newcols], format="csr")
    A_ed_new_rows = sp.hstack(
        [sp.csr_matrix((m - m_old, n_old)), _doc_entity_matrix(new_part, len(docs), m - m_old)],
        format="csr",
    )
    A_ed = sp.vstack([A_ed_old, A_ed_new_rows], format="csr")
    A_ed = rescale_nonzero_mean(A_ed).tocsr()

    M, colsum_M = _assemble_m(A_dd, A_ed, cfg)

    chunks_new = _make_chunks(
        docs,
        doc_entities_new,
        match_keys | {eid: normalize_text_for_matching(k) for k, eid in new_entities.items()},
        doc_offset=n_old,
        chunk_offset=len(index.chunks),
    )
    chunk_emb_new = embedder.embed([cfg.passage_prefix + c["text"] for c in chunks_new])

    index.docs.extend(docs)
    index.chunks.extend(chunks_new)
    index.doc_emb = np.vstack([index.doc_emb, new_emb])
    index.chunk_emb = np.vstack([index.chunk_emb, chunk_emb_new])
    index.A_dd, index.A_ed, index.M, index.colsum_M = A_dd, A_ed, M, colsum_M
    _persist(index)