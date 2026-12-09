"""Página Índice: carregar, diagnosticar, construir, acrescentar e excluir (§9)."""
from __future__ import annotations

import shutil
import time
import traceback

import pandas as pd
import streamlit as st

from streamlit_app.components.config_form import render_index_diff_warning
from streamlit_app.components.index_stats import render_distributions, render_index_stats
from streamlit_app.formatting import friendly_error, icon_label, thousands
from streamlit_app.page_common import blocked_help, load_rag
from streamlit_app.services import (
    build_index,
    clear_caches,
    index_mtime,
    index_stats,
    persist_upload,
    validate_corpus_text,
)
from streamlit_app.settings import DEMO_INDEX_DIR, FAQUAD_DIR, FAQUAD_SOURCE, PROJECT_ROOT
from streamlit_app.state import (
    discover_indexes,
    flash,
    get_cfg,
    get_index_dir,
    index_exists,
    invalidate_rag,
    load_cfg_for,
    relative_label,
    safe_index_dir,
    set_index_dir,
)

st.title(icon_label("indice", "Índice"))
st.caption("Construa, carregue, inspecione e acrescente documentos ao índice ativo.")

index_dir = get_index_dir()
stats = index_stats(str(index_dir), index_mtime(index_dir))
demo = bool(st.session_state.get("ui.demo"))
cfg = get_cfg()
can_call_api = demo or not blocked_help()

# ---------------------------------------------------------------- carregar
with st.container():
    st.subheader(icon_label("indice", "Carregar índice"))
    options = discover_indexes()
    current = relative_label(index_dir)
    if current not in options:
        options = [current, *options]
    left, middle, right = st.columns([2, 2, 1])
    choice = left.selectbox("Índices encontrados", options, index=options.index(current), key="w.idx.select")
    manual = middle.text_input(
        "Caminho livre",
        value="",
        key="w.idx.manual",
        placeholder="index_faquad/",
        help="Resolvido a partir da raiz do projeto; '..' é recusado.",
    )
    load_clicked = right.button(
        icon_label("abrir", "Carregar"), key="w.idx.load", use_container_width=True
    )

if load_clicked:
    try:
        target = safe_index_dir(manual) if manual.strip() else index_dir
    except ValueError as exc:
        st.error(icon_label("erro", str(exc)))
    else:
        set_index_dir(target)
        invalidate_rag()
        clear_caches()
        if index_exists(target):
            flash(
                "ok",
                icon_label(
                    "ok",
                    f"Índice carregado de {relative_label(target)} com "
                    f"{thousands(index_stats(str(target), index_mtime(target))['n_docs'])} documentos.",
                ),
            )
        else:
            flash("aviso", icon_label("aviso", f"Nenhum índice em {relative_label(target)}."))
        st.rerun()

st.divider()
rag = load_rag(show_missing=False)
render_index_stats(stats, rag=rag)
if index_exists(index_dir):
    _, diverged = load_cfg_for(index_dir, cfg)
    render_index_diff_warning(diverged, allow_rebuild=False)
if stats.get("exists") and st.session_state.get("ui.lang") == "pt":
    saved = stats.get("config", {})
    if "chunk_lang" not in saved:
        st.info(
            icon_label(
                "info",
                "Este índice foi construído antes do suporte a idioma na segmentação de "
                "sentenças. Reconstrua para melhorar a segmentação em português.",
            )
        )

st.divider()
render_distributions(stats)

# ---------------------------------------------------------------- construir
st.divider()
st.subheader(icon_label("construir", "Construir novo índice"))
source = st.radio(
    "Fonte do corpus",
    ["Upload JSONL", "Converter FAQuAD", "Demo"],
    horizontal=True,
    key="w.idx.source",
)

if source == "Demo":
    target_dir = (PROJECT_ROOT / DEMO_INDEX_DIR).resolve()
    st.text_input(
        "Diretório de destino",
        value=DEMO_INDEX_DIR,
        disabled=True,
        key="w.idx.target_demo",
        help="Índices de demonstração vão sempre para data/demo_index.",
    )
else:
    target_text = st.text_input(
        "Diretório de destino",
        value=relative_label(index_dir) if index_exists(index_dir) else "index",
        key="w.idx.target",
    )
    try:
        target_dir = safe_index_dir(target_text)
    except ValueError as exc:
        st.error(icon_label("erro", str(exc)))
        target_dir = None

corpus_docs = None
corpus_label = ""

if source == "Upload JSONL":
    upload = st.file_uploader(
        icon_label("enviar", "Corpus (JSONL)"),
        type=["jsonl", "json"],
        key="w.idx.upload",
        help="Uma linha por documento: {'id', 'title', 'text'}.",
    )
    if upload is not None:
        content = upload.getvalue().decode("utf-8", errors="replace")
        validation = validate_corpus_text(content)
        docs, errors = validation["docs"], validation["errors"]
        st.caption(f"Prévia: {len(docs)} linhas válidas · {len(errors)} inválidas")
        if errors:
            st.dataframe(pd.DataFrame(errors), hide_index=True, width="stretch")
        if docs:
            stored = persist_upload(content)
            st.caption(f"Fonte guardada em {relative_label(stored)}")
            st.dataframe(
                pd.DataFrame(
                    [{"id": d.id, "title": d.title, "texto": d.text[:120]} for d in docs[:5]]
                ),
                hide_index=True,
                width="stretch",
            )
            corpus_docs = docs
            corpus_label = f"upload ({len(docs)} documentos)"

elif source == "Converter FAQuAD":
    col_a, col_b = st.columns([2, 1])
    faquad_file = col_a.file_uploader(
        icon_label("enviar", "faquad_train.json"),
        type=["json"],
        key="w.idx.faquad_upload",
        help="Se vazio, usa o faquad_train.json da raiz do repositório.",
    )
    convert_clicked = col_b.button(
        icon_label("construir", "Converter"), key="w.idx.convert", use_container_width=True
    )
    if convert_clicked:
        from faquad import convert_faquad

        source_path = None
        if faquad_file is not None:
            FAQUAD_DIR.mkdir(parents=True, exist_ok=True)
            source_path = FAQUAD_DIR / "faquad_train.json"
            source_path.write_bytes(faquad_file.getvalue())
        elif FAQUAD_SOURCE.exists():
            source_path = FAQUAD_SOURCE
        if source_path is None:
            st.error(icon_label("erro", "Envie o faquad_train.json ou coloque-o na raiz do projeto."))
        else:
            try:
                with st.spinner("Convertendo FAQuAD..."):
                    convert_faquad(source_path, FAQUAD_DIR)
                st.success(icon_label("ok", f"Corpus convertido em {relative_label(FAQUAD_DIR)}."))
            except Exception as exc:  # noqa: BLE001
                message, hint = friendly_error(exc, str(source_path))
                st.error(icon_label("erro", f"{message} {hint}".strip()))
                with st.expander(icon_label("erro", "Detalhes técnicos")):
                    st.code(traceback.format_exc(), language="text")
    corpus_path = FAQUAD_DIR / "corpus.jsonl"
    questions_path = FAQUAD_DIR / "questions.jsonl"
    if corpus_path.exists() and questions_path.exists():
        n_questions = sum(
            1 for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
        validation = validate_corpus_text(corpus_path.read_text(encoding="utf-8"))
        corpus_docs = validation["docs"]
        corpus_label = f"FAQuAD ({len(corpus_docs)} documentos)"
        st.caption(
            f"Corpus FAQuAD disponível: {thousands(len(corpus_docs))} documentos, "
            f"{thousands(n_questions)} perguntas."
        )
        if validation["errors"]:
            st.dataframe(pd.DataFrame(validation["errors"]), hide_index=True, width="stretch")

else:
    from zoomrag.testing import make_corpus

    demo_docs = make_corpus(12)
    corpus_docs = demo_docs
    corpus_label = f"demo ({len(demo_docs)} documentos)"
    st.caption(
        "Corpus sintético de 12 documentos com LLM e embeddings simulados. Sempre disponível."
    )
    st.dataframe(
        pd.DataFrame([{"id": d.id, "title": d.title, "texto": d.text[:100]} for d in demo_docs]),
        hide_index=True,
        width="stretch",
    )

build_demo = demo or source == "Demo"
build_disabled = target_dir is None or not corpus_docs or (not build_demo and not can_call_api)
if st.button(
    icon_label("construir", f"Construir índice ({corpus_label or 'sem corpus'})"),
    key="w.idx.build",
    disabled=build_disabled,
    help=blocked_help() if not build_demo else None,
):
    if corpus_docs and target_dir is not None:
        build_cfg = cfg
        started = time.perf_counter()
        with st.status(icon_label("construir", "Construindo índice..."), expanded=True) as status:
            status.write(
                f"1/3 NER de {len(corpus_docs)} documentos "
                f"(paralelo, {build_cfg.llm_max_concurrency} workers)"
            )
            status.write("Indexação retomável: os documentos já processados estão em cache")
            try:
                build_index(corpus_docs, build_cfg, target_dir, demo=build_demo)
            except Exception as exc:  # noqa: BLE001
                message, hint = friendly_error(exc, str(target_dir))
                status.update(label="Falha na construção", state="error")
                st.error(icon_label("erro", f"{message} {hint}".strip()))
                with st.expander(icon_label("erro", "Detalhes técnicos")):
                    st.code(traceback.format_exc(), language="text")
            else:
                status.write("2/3 embeddings e matrizes")
                status.write("3/3 gravação")
                status.update(label="Índice construído", state="complete")
                clear_caches()
                invalidate_rag()
                set_index_dir(target_dir)
                elapsed = time.perf_counter() - started
                flash("ok", f"Índice construído em {elapsed:.1f} s")
                flash(
                    "ok",
                    icon_label(
                        "ok",
                        f"Índice com {thousands(len(corpus_docs))} documentos em "
                        f"{relative_label(target_dir)}.",
                    ),
                )
                st.rerun()

# ---------------------------------------------------------------- incremental
st.divider()
st.subheader(icon_label("adicionar", "Acréscimo incremental"))
st.caption(
    "Os documentos novos entram em `A_dd` e `A_ed` sem reconstruir o índice (§5.3 do método). "
    "O vocabulário de entidades pode crescer."
)
add_upload = st.file_uploader(
    icon_label("enviar", "Lote de documentos (JSONL)"),
    type=["jsonl", "json"],
    key="w.idx.add_upload",
)
add_docs = None
if add_upload is not None:
    validation = validate_corpus_text(add_upload.getvalue().decode("utf-8", errors="replace"))
    add_docs = validation["docs"]
    st.caption(f"{len(add_docs)} documentos válidos · {len(validation['errors'])} inválidos")
    if add_docs:
        st.info(
            icon_label(
                "info",
                "As entidades novas ainda não são conhecidas: o NER roda no acréscimo e o "
                "vocabulário pode crescer.",
            )
        )
    if validation["errors"]:
        st.dataframe(pd.DataFrame(validation["errors"]), hide_index=True, width="stretch")
    if add_docs:
        st.dataframe(
            pd.DataFrame([{"id": d.id, "title": d.title, "texto": d.text[:120]} for d in add_docs[:5]]),
            hide_index=True,
            width="stretch",
        )

if st.button(
    icon_label("adicionar", f"Adicionar {len(add_docs) if add_docs else 0} documentos"),
    key="w.idx.add",
    disabled=rag is None or not add_docs or (not demo and not can_call_api),
    help=blocked_help(),
):
    before_docs = rag.index.n_docs
    before_entities = rag.index.m_entities
    with st.status(icon_label("adicionar", "Acrescentando documentos..."), expanded=True) as status:
        try:
            rag.add_documents(add_docs)
            status.update(label="Documentos acrescentados", state="complete")
        except Exception as exc:  # noqa: BLE001
            message, hint = friendly_error(exc, str(index_dir))
            status.update(label="Falha no acréscimo", state="error")
            st.error(icon_label("erro", f"{message} {hint}".strip()))
            with st.expander(icon_label("erro", "Detalhes técnicos")):
                st.code(traceback.format_exc(), language="text")
        else:
            clear_caches()
            invalidate_rag()
            flash(
                "ok",
                icon_label(
                    "ok",
                    f"Documentos: {thousands(before_docs)} → {thousands(rag.index.n_docs)} · "
                    f"entidades: {thousands(before_entities)} → {thousands(rag.index.m_entities)}",
                ),
            )
            st.rerun()

# ---------------------------------------------------------------- zona de risco
st.divider()
with st.expander(icon_label("excluir", "Zona de risco")):
    st.caption("A exclusão apaga o diretório inteiro do índice, inclusive os caches.")
    confirm_name = st.text_input(
        "Digite o nome exato do diretório para confirmar",
        key="w.idx.delete_name",
        placeholder=relative_label(index_dir),
    )
    sure = st.checkbox("Tenho certeza", key="w.idx.delete_sure")
    can_delete = (
        sure
        and confirm_name.strip() == relative_label(index_dir)
        and index_exists(index_dir)
        and index_dir.resolve() != PROJECT_ROOT.resolve()
    )
    if st.button(
        icon_label("excluir", "Excluir índice"),
        key="w.idx.delete",
        disabled=not can_delete,
        help="Habilita apenas com o nome exato digitado e a confirmação marcada.",
    ):
        try:
            shutil.rmtree(index_dir)
        except OSError as exc:
            message, hint = friendly_error(exc, str(index_dir))
            st.error(icon_label("erro", f"{message} {hint}".strip()))
        else:
            clear_caches()
            invalidate_rag()
            st.session_state["ui.last_result"] = None
            flash("ok", icon_label("ok", f"Índice em {relative_label(index_dir)} excluído."))
            st.rerun()
