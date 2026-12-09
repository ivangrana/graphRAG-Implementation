"""Fábricas cacheadas do pipeline: única porta de entrada para `zoomrag` (§6).

Nenhuma página instancia clientes nem lê a chave de API diretamente.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import scipy.sparse as sp
import streamlit as st

from zoomrag import ZoomRAG, ZoomRAGConfig
from zoomrag.embed import OpenRouterEmbedder
from zoomrag.testing import FakeEmbedder, FakeLLM
from zoomrag.index import Document
from zoomrag.llm import OpenRouterLLM

from .settings import MissingApiKeyError, PROJECT_ROOT, has_api_key
from .state import INDEX_KEYS, index_exists, load_cfg_for, read_index_config


def make_clients(cfg: ZoomRAGConfig, embed_cache: Path, demo: bool = False):
    if demo:
        return FakeLLM(), FakeEmbedder()
    if not has_api_key():
        raise MissingApiKeyError("Defina OPENROUTER_API_KEY em .streamlit/secrets.toml")
    llm = OpenRouterLLM(timeout=cfg.llm_timeout_s)
    embedder = OpenRouterEmbedder(
        cfg.embed_model, batch_size=cfg.embed_batch_size, cache_dir=Path(embed_cache)
    )
    return llm, embedder


def clone_with_cfg(rag: ZoomRAG, cfg: ZoomRAGConfig) -> ZoomRAG:
    """Visão do mesmo índice com outra configuração de consulta."""
    return ZoomRAG(rag.index, cfg, rag.llm, rag.embedder)


def index_cfg_digest(saved: dict) -> str:
    """Hash apenas dos parâmetros que o índice precisa ter no disco."""
    payload = {key: saved.get(key) for key in sorted(INDEX_KEYS)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def index_mtime(index_dir: Path) -> float:
    path = Path(index_dir)
    if not path.is_dir():
        return 0.0
    stamps = [p.stat().st_mtime for p in path.glob("*") if p.exists()]
    return max(stamps) if stamps else 0.0


@st.cache_resource(show_spinner=False)
def get_rag(
    index_dir: str, mtime: float, cfg_digest: str, demo: bool, token: int = 0
) -> tuple[ZoomRAG | None, list[str]]:
    """Carrega o índice uma única vez por (dir, mtime, configuração, modo)."""
    path = Path(index_dir)
    if not index_exists(path):
        return None, []
    saved = read_index_config(path)
    effective = ZoomRAGConfig.from_dict(saved)
    llm, embedder = make_clients(effective, path / "emb_cache", demo=demo)
    messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rag = ZoomRAG.load(path, llm, embedder, cfg=effective)
    messages = [str(w.message) for w in caught]
    return rag, messages


@st.cache_data(show_spinner=False)
def index_stats(index_dir: str, mtime: float) -> dict:
    """Diagnóstico barato do índice: não carrega `doc_emb`/`chunk_emb`."""
    path = Path(index_dir)
    stats: dict = {
        "exists": index_exists(path),
        "n_docs": 0,
        "n_entities": 0,
        "n_chunks": 0,
        "m_shape": (0, 0),
        "m_nnz": 0,
        "a_dd_nnz": 0,
        "a_ed_nnz": 0,
        "n_ner_cache": 0,
        "n_emb_cache": 0,
        "mtime": mtime,
        "age_s": 0.0,
        "doc_chunk_counts": {},
        "top_entities": [],
        "config": {},
    }
    if not stats["exists"]:
        return stats

    stats["config"] = read_index_config(path)
    surfaces_path = path / "entity_surfaces.json"
    surfaces = {
        int(k): v for k, v in json.loads(surfaces_path.read_text(encoding="utf-8")).items()
    } if surfaces_path.exists() else {}
    vocab_path = path / "entity_vocab.json"
    if vocab_path.exists():
        stats["n_entities"] = len(json.loads(vocab_path.read_text(encoding="utf-8")))
    else:
        stats["n_entities"] = len(surfaces)

    doc_counts: Counter = Counter()
    entity_counts: Counter = Counter()
    docs_path = path / "docs.jsonl"
    if docs_path.exists():
        stats["n_docs"] = sum(1 for line in docs_path.read_text(encoding="utf-8").splitlines() if line.strip())
    chunks_path = path / "chunks.jsonl"
    if chunks_path.exists():
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            stats["n_chunks"] += 1
            doc_counts[row.get("doc_id", "")] += 1
            for eid in row.get("entity_ids", []):
                entity_counts[int(eid)] += 1
    stats["doc_chunk_counts"] = dict(doc_counts)
    stats["top_entities"] = [
        [surfaces.get(eid, str(eid)), count] for eid, count in entity_counts.most_common(20)
    ]

    m_path = path / "M.npz"
    if m_path.exists():
        matrix = sp.load_npz(m_path)
        stats["m_shape"] = tuple(int(v) for v in matrix.shape)
        stats["m_nnz"] = int(matrix.nnz)
    for key, filename in (("a_dd_nnz", "A_dd.npz"), ("a_ed_nnz", "A_ed.npz")):
        artifact = path / filename
        if artifact.exists():
            stats[key] = int(sp.load_npz(artifact).nnz)
    ner_dir = path / "ner_cache"
    stats["n_ner_cache"] = len(list(ner_dir.glob("**/*.json"))) if ner_dir.is_dir() else 0
    emb_dir = path / "emb_cache"
    stats["n_emb_cache"] = len(list(emb_dir.glob("**/*.npy"))) if emb_dir.is_dir() else 0
    stats["age_s"] = max(time.time() - mtime, 0.0) if mtime else 0.0
    return stats


@st.cache_data(show_spinner=False)
def load_jsonl_preview(path: str, mtime: float, limit: int = 5) -> list[dict]:
    rows: list[dict] = []
    try:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    break
    except (OSError, json.JSONDecodeError):
        return []
    return rows


def validate_corpus_text(content: str) -> dict:
    """Valida um corpus JSONL linha a linha antes de virar `Document` (§9.3)."""
    docs: list[Document] = []
    errors: list[dict] = []
    seen: set[str] = set()
    for number, line in enumerate(content.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append({"linha": number, "motivo": f"JSON inválido: {exc.msg}"})
            continue
        if not isinstance(row, dict):
            errors.append({"linha": number, "motivo": "a linha não é um objeto JSON"})
            continue
        doc_id = row.get("id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            errors.append({"linha": number, "motivo": "campo 'id' obrigatório e textual"})
            continue
        doc_id = doc_id.strip()
        if doc_id in seen:
            errors.append({"linha": number, "motivo": f"id duplicado: {doc_id}"})
            continue
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append({"linha": number, "motivo": "campo 'text' obrigatório e não vazio"})
            continue
        truncated = len(text) > 100_000
        seen.add(doc_id)
        docs.append(
            Document(
                id=doc_id,
                title=str(row.get("title") or ""),
                text=text[:100_000].strip(),
            )
        )
        if truncated:
            errors.append({"linha": number, "motivo": "texto acima de 100.000 caracteres: truncado"})
    return {"docs": docs, "errors": errors}


def persist_upload(content: str) -> Path:
    """Guarda o upload em `data/uploads/<sha256>/corpus.jsonl` (§9.3)."""
    digest = hashlib.sha256(content.encode()).hexdigest()[:16]
    folder = PROJECT_ROOT / "data" / "uploads" / digest
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "corpus.jsonl"
    if not target.exists():
        target.write_text(content, encoding="utf-8")
    return target


def build_index(
    corpus: list[Document], cfg: ZoomRAGConfig, index_dir: Path, demo: bool
) -> ZoomRAG:
    llm, embedder = make_clients(cfg, Path(index_dir) / "emb_cache", demo=demo)
    return ZoomRAG.build(corpus, cfg, llm, embedder, out_dir=Path(index_dir))


def clear_caches() -> None:
    get_rag.clear()
    index_stats.clear()
    load_jsonl_preview.clear()


