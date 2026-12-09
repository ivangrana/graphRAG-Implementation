"""Página Consulta: pergunta -> evidências -> resposta (§8)."""
from __future__ import annotations

import time
import traceback

import pandas as pd
import streamlit as st

from zoomrag import ZoomRAGConfig
from zoomrag.eval.metrics import rtpq_summary

from streamlit_app.components.query_results import (
    history_entry,
    render_history,
    render_last_result,
    snapshot,
)
from streamlit_app.formatting import friendly_error, icon_label, seconds_label
from streamlit_app.page_common import api_blocked, blocked_help, load_rag
from streamlit_app.services import clone_with_cfg
from streamlit_app.settings import ICONS, MAX_QUESTIONS
from streamlit_app.state import get_cfg, get_index_dir, load_cfg_for

st.title(icon_label("consulta", "Consulta"))
st.caption("Pergunta, evidências e resposta com rastreabilidade de ponta a ponta.")

index_dir = get_index_dir()
ui_cfg = get_cfg()
rag = load_rag()
blocked = api_blocked()
help_text = blocked_help()

if blocked:
    st.warning(
        icon_label(
            "aviso",
            "Sem chave de API: as consultas estão desabilitadas. Defina "
            "OPENROUTER_API_KEY em .streamlit/secrets.toml ou ative o modo demonstração.",
        )
    )


def local_cfg(top_k_docs: int, keep_ratio: float, use_chunkzoom: bool) -> ZoomRAGConfig:
    base = load_cfg_for(index_dir, ui_cfg)[0] if rag is not None else ui_cfg
    return ZoomRAGConfig.from_dict(
        {
            **base.to_dict(),
            "top_k_docs": int(top_k_docs),
            "chunk_keep_ratio": float(keep_ratio),
            "use_chunkzoom": bool(use_chunkzoom),
        }
    )


def run_single(
    question: str,
    mode: str,
    cfg: ZoomRAGConfig,
) -> None:
    effective_rag = clone_with_cfg(rag, cfg)
    spinner = "Gerando resposta..." if mode == "answer" else "Recuperando evidências..."
    try:
        with st.spinner(spinner):
            started = time.perf_counter()
            answer = effective_rag.answer(question) if mode == "answer" else None
            result = answer.retrieval if answer is not None else effective_rag.retrieve(question)
            total = time.perf_counter() - started
    except Exception as exc:  # noqa: BLE001 - convertido para st.error
        message, hint = friendly_error(exc, str(index_dir))
        st.error(icon_label("erro", f"{message} {hint}".strip()))
        with st.expander(icon_label("erro", "Detalhes técnicos")):
            st.code(traceback.format_exc(), language="text")
        return
    snap = snapshot(
        result,
        answer,
        total,
        top_n=cfg.top_k_docs,
        cfg_dict=cfg.to_dict(),
    )
    st.session_state["ui.last_result"] = snap
    history = st.session_state.get("ui.history", [])
    history.append(
        history_entry(result, answer.answer if answer else None, total, snap=snap)
    )
    st.session_state["ui.history"] = history[-50:]
    st.session_state["ui.history_selected"] = None
    st.toast(f"Consulta concluída em {seconds_label(total)}", icon=ICONS["ok"])


def run_batch(
    questions: list[str],
    mode: str,
    chunk_size: int,
    cfg: ZoomRAGConfig,
) -> None:
    effective_rag = clone_with_cfg(rag, cfg)
    rows: list[dict] = []
    times: list[float] = []
    progress = st.progress(0.0, text="Preparando...")
    with st.status(icon_label("executar", "Executando lote"), expanded=True) as status:
        try:
            for start in range(0, len(questions), chunk_size):
                slice_ = questions[start : start + chunk_size]
                started = time.perf_counter()
                if mode == "answer":
                    answers = effective_rag.answer_batch(slice_)
                    results = [item.retrieval for item in answers]
                else:
                    answers = [None] * len(slice_)
                    results = effective_rag.retrieve_batch(slice_)
                elapsed = time.perf_counter() - started
                per_query = elapsed / max(len(slice_), 1)
                times.extend([per_query] * len(slice_))
                for question, result, answer in zip(slice_, results, answers):
                    rows.append(
                        {
                            "pergunta": question,
                            "docs": len(result.docs),
                            "chunks": len(result.chunks),
                            "tempo_s": round(per_query, 4),
                            "resposta": answer.answer if answer else "—",
                        }
                    )
                done = min(start + chunk_size, len(questions))
                progress.progress(done / len(questions), text=f"{done}/{len(questions)} perguntas")
                status.write(
                    f"Fatia {start // chunk_size + 1}: {len(slice_)} perguntas em {seconds_label(elapsed)}"
                )
                if st.session_state.get("ui.bench_cancel"):
                    st.session_state["ui.bench_cancel"] = False
                    status.update(label="Cancelado", state="error")
                    break
            else:
                status.update(label="Lote concluído", state="complete")
        except Exception as exc:  # noqa: BLE001
            message, hint = friendly_error(exc, str(index_dir))
            status.update(label="Erro no lote", state="error")
            st.error(icon_label("erro", f"{message} {hint}".strip()))
            with st.expander(icon_label("erro", "Detalhes técnicos")):
                st.code(traceback.format_exc(), language="text")
            progress.empty()
            return
    progress.empty()

    frame = pd.DataFrame(rows)
    st.markdown(f"#### {icon_label('lote', 'Resultados por pergunta')}")
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "pergunta": st.column_config.TextColumn(width="large"),
            "tempo_s": st.column_config.NumberColumn(format="%.4f", width="small"),
            "resposta": st.column_config.TextColumn(width="medium"),
        },
    )
    summary = rtpq_summary(times)
    st.caption(
        f"RTPQ médio {seconds_label(summary['mean'])} · "
        f"P95 {seconds_label(summary['p95'])} · P99 {seconds_label(summary['p99'])}"
    )
    st.download_button(
        icon_label("baixar", "Baixar resultados (CSV)"),
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name="zoomrag_lote.csv",
        mime="text/csv",
        key="w.batch.download",
    )


# Recarrega a pergunta escolhida no histórico antes de criar o widget (§8.6).
_pending_question = st.session_state.pop("ui.pending_query", None)
if _pending_question is not None:
    st.session_state["w.query.text"] = _pending_question

with st.form("w.query.form"):
    question = st.text_input(
        icon_label("pergunta", "Pergunta"),
        placeholder="Ex.: Quem escreveu Hamlet?",
        key="w.query.text",
    )
    mode_label = st.radio(
        "Modo",
        ["Recuperar evidências", "Recuperar + responder"],
        horizontal=True,
        key="w.query.mode",
    )
    with st.expander(icon_label("configuracao", "Ajustes só desta consulta")):
        top_k_docs = st.number_input(
            icon_label("configuracao", "top_k_docs"),
            1,
            50,
            value=min(max(int(ui_cfg.top_k_docs), 1), 50),
            key="w.query.top_k",
        )
        keep_ratio = st.slider(
            icon_label("configuracao", "chunk_keep_ratio"),
            0.1,
            1.0,
            value=min(max(float(ui_cfg.chunk_keep_ratio), 0.1), 1.0),
            step=0.05,
            key="w.query.keep",
        )
        use_chunkzoom = st.toggle(
            icon_label("configuracao", "use_chunkzoom"),
            value=bool(ui_cfg.use_chunkzoom),
            key="w.query.chunkzoom",
        )
    submitted = st.form_submit_button(
        icon_label("executar", "Consultar"),
        disabled=blocked or rag is None,
        help=help_text or "Executa retrieve/answer com os ajustes acima.",
    )

if submitted:
    if rag is None:
        st.info(icon_label("info", "Nenhum índice disponível. Construa um na página Índice."))
    elif not question.strip():
        st.error(icon_label("erro", "Digite uma pergunta."))
    else:
        run_single(
            question.strip(),
            "answer" if mode_label == "Recuperar + responder" else "retrieve",
            local_cfg(int(top_k_docs), float(keep_ratio), bool(use_chunkzoom)),
        )

st.divider()
tab_single, tab_batch = st.tabs(
    [icon_label("consulta", "Consulta única"), icon_label("lote", "Lote")]
)

with tab_single:
    render_last_result(rag)

with tab_batch:
    batch_text = st.text_area(
        icon_label("lote", "Perguntas (uma por linha)"),
        height=160,
        key="w.batch.text",
        placeholder="Quem escreveu Hamlet?\nOnde fica o Instituto Butantan?",
    )
    batch_size_input = st.number_input(
        icon_label("lote", "Tamanho do lote"),
        1,
        256,
        value=min(max(int(ui_cfg.batch_size), 1), 256),
        key="w.batch.size",
    )
    batch_mode = st.radio(
        "Modo do lote",
        ["Recuperar evidências", "Recuperar + responder"],
        horizontal=True,
        key="w.batch.mode",
    )
    if st.button(
        icon_label("executar", "Executar lote"),
        key="w.batch.run",
        disabled=blocked or rag is None,
        help=help_text or "Cada fatia chama retrieve_batch/answer_batch uma única vez.",
    ):
        questions = [line.strip() for line in batch_text.splitlines() if line.strip()]
        if not questions:
            st.error(icon_label("erro", "Digite pelo menos uma pergunta."))
        else:
            if len(questions) > MAX_QUESTIONS:
                st.warning(
                    icon_label(
                        "aviso",
                        f"{len(questions)} perguntas enviadas; apenas as primeiras "
                        f"{MAX_QUESTIONS} serão processadas.",
                    )
                )
                questions = questions[:MAX_QUESTIONS]
            run_batch(
                questions,
                "answer" if batch_mode == "Recuperar + responder" else "retrieve",
                int(batch_size_input),
                local_cfg(int(top_k_docs), float(keep_ratio), bool(use_chunkzoom)),
            )

st.divider()
render_history()
