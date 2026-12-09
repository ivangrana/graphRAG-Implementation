"""Página Avaliação: benchmark em UI sobre `zoomrag.eval.metrics` (§11)."""
from __future__ import annotations

import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from zoomrag.eval.metrics import best_over_answers, evidence_recall, rtpq_summary

from streamlit_app.formatting import (
    friendly_error,
    icon_label,
    score,
    seconds_label,
)
from streamlit_app.page_common import api_blocked, blocked_help, load_rag
from streamlit_app.services import clone_with_cfg
from streamlit_app.settings import ICONS, RUNS_DIR
from streamlit_app.state import faquad_paths, get_cfg, get_index_dir, ensure_data_dirs, load_cfg_for

st.title(icon_label("avaliacao", "Avaliação"))
st.caption(
    "Reimplementa em UI o que `python -m zoomrag.eval.run_benchmark` faz na CLI, "
    "com as mesmas fórmulas de `zoomrag.eval.metrics`."
)

index_dir = get_index_dir()
ui_cfg = get_cfg()
rag = load_rag()
blocked = api_blocked()
help_text = blocked_help()

if rag is None:
    st.stop()

default_corpus, default_questions = faquad_paths()

with st.form("w.bench.form"):
    col_a, col_b = st.columns(2)
    corpus_path = col_a.text_input(
        icon_label("documentos", "Corpus (JSONL)"),
        value=str(default_corpus) if default_corpus else "",
        key="w.bench.corpus",
    )
    questions_path = col_b.text_input(
        icon_label("pergunta", "Perguntas (JSONL)"),
        value=str(default_questions) if default_questions else "",
        key="w.bench.questions",
    )
    col_c, col_d, col_e = st.columns(3)
    limit = col_c.number_input("Limite de perguntas", 1, 100_000, value=1000, key="w.bench.limit")
    bench_batch = col_d.number_input(
        "Tamanho do lote", 1, 512, value=int(ui_cfg.batch_size), key="w.bench.batch"
    )
    with_answers = col_e.checkbox(
        "Gerar respostas (EM/F1)",
        value=False,
        key="w.bench.answers",
        help="Custa uma chamada de LLM por pergunta.",
    )
    run_clicked = st.form_submit_button(
        icon_label("benchmark", "Executar avaliação"), disabled=blocked, help=help_text
    )

if with_answers:
    st.warning(
        icon_label(
            "aviso",
            f"Gerar respostas custa 1 chamada de LLM por pergunta "
            f"(~{int(limit) * 0.6:.0f} s estimados para {int(limit)} perguntas).",
        )
    )


def _request_cancel() -> None:
    st.session_state["ui.bench_cancel"] = True


st.button(
    icon_label("erro", "Cancelar avaliação em andamento"),
    key="w.bench.cancel",
    on_click=_request_cancel,
    help="O laço verifica o pedido entre fatias (cancelamento cooperativo).",
)


def load_questions(path: Path, limit_n: int) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= limit_n:
                break
    return rows


def run_benchmark(
    corpus_file: Path,
    questions_file: Path,
    limit_n: int,
    batch_size: int,
    answers_flag: bool,
) -> None:
    questions = load_questions(questions_file, limit_n)
    if not questions:
        st.error(icon_label("erro", "Nenhuma pergunta encontrada no arquivo."))
        return

    effective = load_cfg_for(index_dir, ui_cfg)[0]
    effective.batch_size = int(batch_size)
    benchmark_rag = clone_with_cfg(rag, effective)

    st.session_state["ui.bench_cancel"] = False
    rows: list[dict] = []
    times: list[float] = []
    em_sum = f1_sum = recall_sum = 0.0
    answered = 0
    started_all = time.perf_counter()
    progress = st.progress(0.0, text="Preparando...")
    with st.status(icon_label("benchmark", "Executando avaliação"), expanded=True) as status:
        try:
            for start in range(0, len(questions), int(batch_size)):
                if st.session_state.get("ui.bench_cancel"):
                    status.update(label="Avaliação cancelada", state="error")
                    break
                slice_ = questions[start : start + int(batch_size)]
                query_texts = [row["question"] for row in slice_]
                started = time.perf_counter()
                if answers_flag:
                    answers = benchmark_rag.answer_batch(query_texts)
                    results = [item.retrieval for item in answers]
                else:
                    answers = [None] * len(query_texts)
                    results = benchmark_rag.retrieve_batch(query_texts)
                elapsed = time.perf_counter() - started
                per_query = elapsed / max(len(slice_), 1)
                times.extend([per_query] * len(slice_))

                for row, result, answer in zip(slice_, results, answers):
                    retrieved = [rag.index.docs[doc_idx].id for doc_idx, _ in result.docs]
                    recall = evidence_recall(retrieved, row.get("supporting_ids", []))
                    em = f1 = None
                    answer_text = ""
                    if answer is not None:
                        answer_text = answer.answer
                        em, f1 = best_over_answers(answer.answer, row.get("answers", []))
                        em_sum += em
                        f1_sum += f1
                        answered += 1
                    recall_sum += recall
                    rows.append(
                        {
                            "pergunta": row["question"],
                            "recall": recall,
                            "em": em,
                            "f1": f1,
                            "time_s": per_query,
                            "docs_recuperados": len(result.docs),
                            "resposta": answer_text or "—",
                        }
                    )
                done = min(start + int(batch_size), len(questions))
                progress.progress(done / len(questions), text=f"{done}/{len(questions)} perguntas")
                status.write(f"Fatia {start // int(batch_size) + 1} concluída em {seconds_label(elapsed)}")
            else:
                status.update(label="Avaliação concluída", state="complete")
        except Exception as exc:  # noqa: BLE001
            message, hint = friendly_error(exc, str(index_dir))
            status.update(label="Falha na avaliação", state="error")
            st.error(icon_label("erro", f"{message} {hint}".strip()))
            with st.expander(icon_label("erro", "Detalhes técnicos")):
                st.code(traceback.format_exc(), language="text")
            progress.empty()
            return
    progress.empty()

    total_duration = time.perf_counter() - started_all
    summary = rtpq_summary(times)
    aggregate = {
        "recall": recall_sum / max(len(rows), 1),
        "em": em_sum / answered if answered else None,
        "f1": f1_sum / answered if answered else None,
        "rtpq_mean": summary["mean"],
        "rtpq_p95": summary["p95"],
        "rtpq_p99": summary["p99"],
        "n_questions": len(rows),
        "answered": answered,
        "duration_s": total_duration,
        "batch_size": int(batch_size),
        "limit": int(limit_n),
        "answers": bool(answers_flag),
        "corpus": str(corpus_file),
        "questions": str(questions_file),
        "index_dir": str(index_dir),
    }
    st.session_state["ui.bench_run"] = {
        "aggregate": aggregate,
        "rows": rows,
        "config": effective.to_dict(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    ensure_data_dirs()
    run_path = RUNS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    run_path.write_text(
        json.dumps(
            {
                "timestamp": st.session_state["ui.bench_run"]["timestamp"],
                **aggregate,
                "config": effective.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    st.toast("Avaliação concluída", icon=ICONS["ok"])


if run_clicked:
    if not corpus_path.strip() or not questions_path.strip():
        st.error(icon_label("erro", "Informe os caminhos do corpus e das perguntas."))
    else:
        corpus_file = Path(corpus_path).expanduser()
        questions_file = Path(questions_path).expanduser()
        if not questions_file.exists():
            st.error(icon_label("erro", f"Arquivo de perguntas não encontrado: {questions_file}"))
        elif not corpus_file.exists():
            st.error(icon_label("erro", f"Arquivo de corpus não encontrado: {corpus_file}"))
        else:
            run_benchmark(
                corpus_file, questions_file, int(limit), int(bench_batch), bool(with_answers)
            )

bench_run = st.session_state.get("ui.bench_run")
tab_result, tab_compare, tab_sweep = st.tabs(
    [
        icon_label("benchmark", "Resultados"),
        icon_label("comparar", "Comparar execuções"),
        icon_label("tempos", "Sweep de latência"),
    ]
)

with tab_result:
    if not bench_run:
        st.caption("Execute uma avaliação para ver as métricas.")
    else:
        aggregate = bench_run["aggregate"]
        cols = st.columns(4)
        cols[0].metric("Recall de evidência", score(aggregate["recall"]))
        cols[1].metric(
            "EM",
            score(aggregate["em"]) if aggregate["em"] is not None else "—",
        )
        cols[2].metric(
            "F1",
            score(aggregate["f1"]) if aggregate["f1"] is not None else "—",
        )
        cols[3].metric("RTPQ médio", seconds_label(aggregate["rtpq_mean"]))
        st.caption(
            f"P95 {seconds_label(aggregate['rtpq_p95'])} · "
            f"P99 {seconds_label(aggregate['rtpq_p99'])} · "
            f"{aggregate['n_questions']} perguntas · lote {aggregate['batch_size']}"
        )
        if aggregate["em"] is None:
            st.caption("EM/F1 exigem geração de respostas; marque a opção antes de executar.")

        frame = pd.DataFrame(bench_run["rows"])
        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            column_config={
                "pergunta": st.column_config.TextColumn(width="large"),
                "recall": st.column_config.NumberColumn(format="%.4f", width="small"),
                "em": st.column_config.NumberColumn(format="%.4f", width="small"),
                "f1": st.column_config.NumberColumn(format="%.4f", width="small"),
                "time_s": st.column_config.NumberColumn(format="%.4f", width="small"),
                "docs_recuperados": st.column_config.NumberColumn(width="small"),
            },
        )
        export = cols_download = st.columns(3)
        export[0].download_button(
            icon_label("baixar", "CSV por pergunta"),
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="zoomrag_avaliacao.csv",
            mime="text/csv",
            key="w.bench.csv",
        )
        export[1].download_button(
            icon_label("baixar", "JSON completo"),
            data=json.dumps(bench_run, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="zoomrag_avaliacao.json",
            mime="application/json",
            key="w.bench.json",
        )
        report = "\n".join(
            [
                "# Relatório de avaliação — ZoomRAG",
                "",
                f"- Execução: {bench_run['timestamp']}",
                f"- Índice: `{aggregate['index_dir']}`",
                f"- Perguntas: {aggregate['n_questions']} (limite {aggregate['limit']})",
                f"- Lote: {aggregate['batch_size']}",
                f"- Respostas geradas: {'sim' if aggregate['answers'] else 'não'}",
                "",
                "## Métricas",
                "",
                f"- Recall de evidência: {score(aggregate['recall'])}",
                f"- EM: {score(aggregate['em']) if aggregate['em'] is not None else '—'}",
                f"- F1: {score(aggregate['f1']) if aggregate['f1'] is not None else '—'}",
                f"- RTPQ médio: {seconds_label(aggregate['rtpq_mean'])}",
                f"- RTPQ P95: {seconds_label(aggregate['rtpq_p95'])}",
                f"- RTPQ P99: {seconds_label(aggregate['rtpq_p99'])}",
                "",
                "## Configuração",
                "",
                "```json",
                json.dumps(bench_run["config"], indent=2, ensure_ascii=False),
                "```",
            ]
        )
        export[2].download_button(
            icon_label("baixar", "Relatório (Markdown)"),
            data=report.encode("utf-8"),
            file_name="zoomrag_relatorio.md",
            mime="text/markdown",
            key="w.bench.md",
        )

with tab_compare:
    ensure_data_dirs()
    runs = sorted(RUNS_DIR.glob("*.json"))
    if not runs:
        st.caption("Nenhuma execução gravada ainda em data/ui_runs/.")
    else:
        records = []
        for path in runs:
            try:
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        frame = pd.DataFrame(
            [
                {
                    "execução": row.get("timestamp", ""),
                    "recall": row.get("recall"),
                    "EM": row.get("em"),
                    "F1": row.get("f1"),
                    "RTPQ p95": row.get("rtpq_p95"),
                    "perguntas": row.get("n_questions"),
                }
                for row in records
            ]
        )
        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            column_config={
                "recall": st.column_config.NumberColumn(format="%.4f", width="small"),
                "EM": st.column_config.NumberColumn(format="%.4f", width="small"),
                "F1": st.column_config.NumberColumn(format="%.4f", width="small"),
                "RTPQ p95": st.column_config.NumberColumn(format="%.4f", width="small"),
            },
        )
        chart = frame.dropna(subset=["F1"]).set_index("execução")[["F1"]]
        if not chart.empty:
            st.line_chart(chart, height=240)
        else:
            st.caption("Nenhuma execução com respostas geradas para comparar F1.")

with tab_sweep:
    st.caption(
        "Reproduz a tendência das Tabelas 12–13: RTPQ médio para diferentes tamanhos de lote."
    )
    sweep_sizes = st.multiselect(
        "Tamanhos de lote", [1, 4, 16, 64], default=[1, 4, 16, 64], key="w.bench.sweep_sizes"
    )
    sweep_limit = st.number_input(
        "Perguntas do sweep", 1, 1000, value=min(100, int(limit)), key="w.bench.sweep_limit"
    )
    if st.button(
        icon_label("tempos", "Executar sweep"),
        key="w.bench.sweep_run",
        disabled=blocked or not sweep_sizes,
        help=help_text,
    ):
        if not questions_path.strip() or not Path(questions_path).expanduser().exists():
            st.error(icon_label("erro", "Informe um arquivo de perguntas válido."))
        else:
            questions = load_questions(Path(questions_path).expanduser(), int(sweep_limit))
            effective = load_cfg_for(index_dir, ui_cfg)[0]
            sweep_rag = clone_with_cfg(rag, effective)
            texts = [row["question"] for row in questions]
            results = []
            with st.status(icon_label("tempos", "Medindo lotes"), expanded=True) as status:
                for size in sweep_sizes:
                    times = []
                    for start in range(0, len(texts), int(size)):
                        slice_ = texts[start : start + int(size)]
                        clock = time.perf_counter()
                        sweep_rag.retrieve_batch(slice_)
                        times.append((time.perf_counter() - clock) / max(len(slice_), 1))
                    summary = rtpq_summary(times)
                    results.append(
                        {"lote": size, "rtpq_medio_s": summary["mean"], "p95_s": summary["p95"]}
                    )
                    status.write(f"lote {size}: RTPQ médio {seconds_label(summary['mean'])}")
                status.update(label="Sweep concluído", state="complete")
            frame = pd.DataFrame(results).set_index("lote")
            st.dataframe(frame, width="stretch")
            st.bar_chart(frame[["rtpq_medio_s"]], height=240)
