"""Renderização de resultados da consulta: resposta, tempos, docs e chunks (§8)."""
from __future__ import annotations

import json
import math
from datetime import datetime

import pandas as pd
import streamlit as st

from zoomrag import ZoomRAG, ZoomRAGConfig
from zoomrag.generate import split_cot
from zoomrag.pipeline import Answer, RetrievalResult

from ..formatting import (
    TIMING_LABELS,
    icon_label,
    score,
    seconds_label,
    slug,
    truncate,
)
DOC_TEXT_LIMIT = 20_000


def render_answer_card(ans: Answer) -> None:
    thought, answer = split_cot(ans.raw) if ans.raw else ("", ans.answer)
    answer = answer or ans.answer
    st.markdown("### Resposta")
    st.markdown(f"**{answer}**")
    if thought:
        with st.expander(icon_label("raciocinio", "Raciocínio (Thought)")):
            st.markdown(thought)
    with st.expander(icon_label("resposta", "Copiar resposta")):
        st.code(answer, language=None)


def render_timings(timings: dict[str, float], total_s: float | None = None) -> None:
    stages = [(TIMING_LABELS[key], timings[key]) for key in TIMING_LABELS if key in timings]
    if not stages:
        return
    if total_s is not None:
        st.caption(f"{icon_label('tempos', 'Tempo total')}: {seconds_label(total_s)}")
    st.caption(" · ".join(f"{label} {seconds_label(value)}" for label, value in stages))
    chart = pd.DataFrame(
        {"etapa": [label for label, _ in stages], "segundos": [value for _, value in stages]}
    ).set_index("etapa")
    st.bar_chart(chart, height=180)


def _doc_rows(rag: ZoomRAG, result: RetrievalResult) -> list[dict]:
    index = rag.index
    rows = []
    for position, (doc_idx, doc_score) in enumerate(result.docs, start=1):
        doc = index.docs[doc_idx]
        rows.append(
            {
                "#": position,
                "Documento": doc.title or doc.id,
                "ID": doc.id,
                "Score": float(doc_score),
                "Chunks": sum(1 for chunk in index.chunks if chunk["doc_idx"] == doc_idx),
                "_doc_idx": doc_idx,
            }
        )
    return rows


def render_docs_table(rag: ZoomRAG, result: RetrievalResult, top_n: int | None = None) -> None:
    rows = _doc_rows(rag, result)
    total = len(rows)
    shown = rows[: top_n or total]
    st.markdown(f"#### {icon_label('documentos', 'Documentos')} (top-{len(shown)} de {total})")
    if not shown:
        st.info("Nenhum documento recuperado.")
        return
    st.dataframe(
        pd.DataFrame([{k: v for k, v in row.items() if not k.startswith("_")} for row in shown]),
        hide_index=True,
        width="stretch",
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Documento": st.column_config.TextColumn(width="large"),
            "ID": st.column_config.TextColumn(width="medium"),
            "Score": st.column_config.NumberColumn(format="%.4f", width="small"),
            "Chunks": st.column_config.NumberColumn(width="small"),
        },
    )
    for row in shown:
        doc = rag.index.docs[row["_doc_idx"]]
        with st.expander(icon_label("abrir", f"#{row['#']} {doc.title or doc.id}")):
            if len(doc.text) > DOC_TEXT_LIMIT:
                st.caption(
                    f"Texto truncado em {DOC_TEXT_LIMIT} caracteres de {len(doc.text)}."
                )
                st.markdown(doc.text[:DOC_TEXT_LIMIT])
            else:
                st.markdown(doc.text)


def chunk_entities(rag: ZoomRAG, chunk: dict) -> str:
    return " · ".join(
        rag.index.entity_surfaces.get(eid, str(eid)) for eid in chunk.get("entity_ids", [])
    )


def render_chunks(rag: ZoomRAG, result: RetrievalResult, cfg: ZoomRAGConfig) -> None:
    index = rag.index
    doc_set = {doc_idx for doc_idx, _ in result.docs}
    local_total = sum(1 for chunk in index.chunks if chunk["doc_idx"] in doc_set)
    st.markdown(
        f"#### {icon_label('chunks', 'Chunks de evidência')} "
        f"({len(result.chunks)} de {local_total} mantidos)"
    )
    if not result.chunks:
        st.info("Nenhum chunk de evidência selecionado.")
        return
    rows = []
    for position, (chunk_idx, chunk_score) in enumerate(result.chunks, start=1):
        chunk = index.chunks[chunk_idx]
        doc = index.docs[chunk["doc_idx"]]
        rows.append(
            {
                "#": position,
                "Score": float(chunk_score),
                "Documento": doc.title or doc.id,
                "Sentença": int(chunk["pos"]),
                "Texto": truncate(chunk["text"], 240),
                "Entidades": chunk_entities(rag, chunk),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Score": st.column_config.NumberColumn(format="%.4f", width="small"),
            "Documento": st.column_config.TextColumn(width="medium"),
            "Sentença": st.column_config.NumberColumn(width="small"),
            "Texto": st.column_config.TextColumn(width="large"),
            "Entidades": st.column_config.TextColumn(width="medium"),
        },
    )
    long_chunks = [
        (position, index.chunks[chunk_idx])
        for position, (chunk_idx, _) in enumerate(result.chunks, start=1)
        if len(index.chunks[chunk_idx]["text"]) > 240
    ]
    if long_chunks:
        with st.expander(icon_label("chunks", "Textos integrais dos chunks")):
            for position, chunk in long_chunks:
                doc = index.docs[chunk["doc_idx"]]
                st.markdown(f"**#{position} · {doc.title or doc.id} · sentença {chunk['pos']}**")
                st.markdown(chunk["text"])
    if cfg.use_chunkzoom and local_total:
        keep = math.ceil(cfg.chunk_keep_ratio * local_total)
        st.caption(
            f"Regra de retenção: ceil({cfg.chunk_keep_ratio:.2f} × {local_total}) = {keep} chunks."
        )


def history_entry(
    result: RetrievalResult, answer: str | None, total_s: float, snap: dict | None = None
) -> dict:
    return {
        "hora": datetime.now().strftime("%H:%M:%S"),
        "pergunta": result.query,
        "modo": "answer" if answer is not None else "retrieve",
        "total_s": total_s,
        "n_docs": len(result.docs),
        "n_chunks": len(result.chunks),
        "resposta": answer or "",
        "_snapshot": snap,
    }


def render_history() -> None:
    history = st.session_state.get("ui.history", [])
    with st.expander(icon_label("historico", "Histórico desta sessão")):
        if not history:
            st.caption("Nenhuma consulta nesta sessão.")
            return
        ordered = list(reversed(history))
        frame = pd.DataFrame(
            [
                {
                    "hora": row["hora"],
                    "pergunta": row["pergunta"],
                    "modo": "Resposta" if row["modo"] == "answer" else "Evidências",
                    "total_s": row["total_s"],
                    "docs": row["n_docs"],
                    "chunks": row["n_chunks"],
                    "resposta": row.get("resposta", ""),
                }
                for row in ordered
            ]
        )
        event = st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key="w.query.history",
            column_config={
                "pergunta": st.column_config.TextColumn(width="large"),
                "resposta": st.column_config.TextColumn(width="medium"),
                "total_s": st.column_config.NumberColumn(format="%.2f", width="small"),
                "docs": st.column_config.NumberColumn(width="small"),
                "chunks": st.column_config.NumberColumn(width="small"),
            },
        )
        selected = getattr(getattr(event, "selection", None), "rows", [])
        if selected and selected[0] < len(ordered):
            row = ordered[selected[0]]
            marker = f"{row['hora']}|{row['pergunta']}"
            if st.session_state.get("ui.history_selected") != marker:
                st.session_state["ui.history_selected"] = marker
                st.session_state["ui.pending_query"] = row["pergunta"]
                if row.get("_snapshot"):
                    st.session_state["ui.last_result"] = row["_snapshot"]
                st.rerun()
        st.caption(
            "Clique em uma linha para recarregar aquela consulta. "
            "Histórico apenas visual: nada é reenviado ao modelo."
        )


def result_payload(
    rag: ZoomRAG, result: RetrievalResult, answer: Answer | None, total_s: float
) -> dict:
    index = rag.index
    payload = {
        "pergunta": result.query,
        "modo": "answer" if answer is not None else "retrieve",
        "total_s": total_s,
        "timings": {TIMING_LABELS.get(k, k): v for k, v in result.timings.items()},
        "docs": [
            {
                "rank": position,
                "id": index.docs[doc_idx].id,
                "title": index.docs[doc_idx].title,
                "score": float(doc_score),
            }
            for position, (doc_idx, doc_score) in enumerate(result.docs, start=1)
        ],
        "chunks": [
            {
                "rank": position,
                "chunk_idx": int(chunk_idx),
                "score": float(chunk_score),
                "doc_id": index.docs[index.chunks[chunk_idx]["doc_idx"]].id,
                "pos": int(index.chunks[chunk_idx]["pos"]),
                "text": index.chunks[chunk_idx]["text"],
                "entities": [
                    index.entity_surfaces.get(eid, str(eid))
                    for eid in index.chunks[chunk_idx].get("entity_ids", [])
                ],
            }
            for position, (chunk_idx, chunk_score) in enumerate(result.chunks, start=1)
        ],
    }
    if answer is not None:
        thought, parsed = split_cot(answer.raw) if answer.raw else ("", answer.answer)
        payload["resposta"] = parsed or answer.answer
        payload["raciocinio"] = thought
        payload["saida_bruta"] = answer.raw
    return payload


def snapshot(
    result: RetrievalResult,
    answer: Answer | None,
    total_s: float,
    top_n: int | None,
    cfg_dict: dict | None = None,
) -> dict:
    return {
        "query": result.query,
        "docs": [(int(doc_idx), float(doc_score)) for doc_idx, doc_score in result.docs],
        "chunks": [(int(chunk_idx), float(chunk_score)) for chunk_idx, chunk_score in result.chunks],
        "timings": dict(result.timings),
        "answer": answer.answer if answer is not None else None,
        "raw": answer.raw if answer is not None else "",
        "total_s": total_s,
        "top_n": top_n,
        "cfg_dict": cfg_dict or {},
    }


def render_last_result(rag: ZoomRAG | None) -> None:
    """Renderiza o último resultado guardado em `ui.last_result` (§8.2)."""
    last = st.session_state.get("ui.last_result")
    if not last:
        st.caption("A resposta e as evidências da consulta aparecem aqui.")
        return
    if rag is None:
        st.info("Nenhum índice disponível. Construa um na página Índice.")
        return
    index = rag.index
    if any(doc_idx >= index.n_docs for doc_idx, _ in last["docs"]) or any(
        chunk_idx >= len(index.chunks) for chunk_idx, _ in last["chunks"]
    ):
        st.session_state["ui.last_result"] = None
        st.info("O índice mudou desde a última consulta; refaça a busca.")
        return
    result = RetrievalResult(
        query=last["query"],
        docs=[(int(doc_idx), float(doc_score)) for doc_idx, doc_score in last["docs"]],
        chunks=[(int(chunk_idx), float(chunk_score)) for chunk_idx, chunk_score in last["chunks"]],
        timings=last.get("timings", {}),
    )
    cfg = ZoomRAGConfig.from_dict(last.get("cfg_dict") or {})
    answer = (
        Answer(query=result.query, answer=last["answer"], retrieval=result, raw=last.get("raw", ""))
        if last.get("answer") is not None
        else None
    )
    if answer is not None:
        render_answer_card(answer)
        st.divider()
    render_timings(result.timings, last.get("total_s"))
    st.divider()
    render_docs_table(rag, result, top_n=last.get("top_n"))
    st.divider()
    render_chunks(rag, result, cfg)

    payload = result_payload(rag, result, answer, last.get("total_s", 0.0))
    st.download_button(
        icon_label("baixar", "Baixar resultados (JSON)"),
        data=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"zoomrag_{slug(result.query)}.json",
        mime="application/json",
        key="w.query.download",
    )
