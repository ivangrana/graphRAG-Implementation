"""Métricas e tabelas de diagnóstico do índice (§9.2)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from zoomrag import ZoomRAG

from ..formatting import age_label, human_size, icon_label, thousands

MATRIX_BYTES_PER_NNZ = 12


def estimated_memory(stats: dict, doc_emb_bytes: int = 0, chunk_emb_bytes: int = 0) -> int:
    return (
        stats["m_nnz"] * MATRIX_BYTES_PER_NNZ
        + stats["a_dd_nnz"] * MATRIX_BYTES_PER_NNZ
        + stats["a_ed_nnz"] * MATRIX_BYTES_PER_NNZ
        + doc_emb_bytes
        + chunk_emb_bytes
    )


def render_index_stats(stats: dict, rag: ZoomRAG | None = None) -> None:
    if not stats.get("exists"):
        st.info("Nenhum índice neste diretório. Construa um abaixo.")
        return
    cols = st.columns(4)
    cols[0].metric(icon_label("documentos", "Documentos"), thousands(stats["n_docs"]))
    cols[1].metric(icon_label("entidades", "Entidades"), thousands(stats["n_entities"]))
    cols[2].metric(icon_label("chunks", "Chunks"), thousands(stats["n_chunks"]))
    cols[3].metric(icon_label("tempos", "Idade"), age_label(stats["age_s"]))

    shape = stats.get("m_shape", (0, 0))
    st.caption(
        f"M: {shape[0]}×{shape[1]} ({thousands(stats['m_nnz'])} nnz) · "
        f"A_dd nnz {thousands(stats['a_dd_nnz'])} · A_ed nnz {thousands(stats['a_ed_nnz'])}"
    )
    doc_emb_bytes = int(rag.index.doc_emb.nbytes) if rag is not None else 0
    chunk_emb_bytes = int(rag.index.chunk_emb.nbytes) if rag is not None else 0
    memory = estimated_memory(stats, doc_emb_bytes, chunk_emb_bytes)
    dim = f" · embed dim {rag.index.doc_emb.shape[1]}" if rag is not None and rag.index.doc_emb.size else ""
    st.caption(
        f"cache: {thousands(stats['n_ner_cache'])} NER · "
        f"{thousands(stats['n_emb_cache'])} embeddings · "
        f"memória estimada {human_size(memory)}{dim}"
    )
    config = stats.get("config", {})
    if config:
        st.caption(
            f"modelos (embed / ner / resp): {config.get('embed_model', '—')} / "
            f"{config.get('ner_model', '—')} / {config.get('answer_model', '—')}"
        )


def render_distributions(stats: dict) -> None:
    counts = stats.get("doc_chunk_counts") or {}
    if counts:
        st.markdown(f"#### {icon_label('chunks', 'Chunks por documento')}")
        frame = pd.DataFrame({"chunks": list(counts.values())})
        bins = min(10, max(3, frame["chunks"].nunique()))
        frame["faixa"] = pd.cut(frame["chunks"], bins=bins)
        histogram = frame.groupby("faixa", observed=False).size().reset_index(name="documentos")
        histogram["faixa"] = histogram["faixa"].astype(str)
        st.bar_chart(histogram.set_index("faixa"), height=220)

    top_entities = stats.get("top_entities") or []
    if top_entities:
        st.markdown(f"#### {icon_label('entidades', 'Top-20 entidades por frequência')}")
        frame = pd.DataFrame(top_entities, columns=["entidade", "chunks"]).set_index("entidade")
        st.bar_chart(frame, height=260)
