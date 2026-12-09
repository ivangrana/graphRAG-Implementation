"""Barra lateral global: status do índice, modo demo, idioma e cache (§7)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from ..formatting import age_label, icon_label, thousands
from ..services import clear_caches, index_mtime, index_stats
from ..settings import DEMO_INDEX_DIR, ICONS, LANG_LABELS, has_api_key
from ..state import (
    bump_lang_env,
    discover_indexes,
    get_cfg,
    get_index_dir,
    index_exists,
    invalidate_rag,
    relative_label,
    safe_index_dir,
    set_index_dir,
    sync_index_widget,
)


def _apply_index_dir() -> None:
    try:
        path = safe_index_dir(st.session_state.get("w.index_dir", ""))
    except ValueError as exc:
        st.session_state["ui.index_error"] = str(exc)
        return
    st.session_state.pop("ui.index_error", None)
    st.session_state["ui.index_dir"] = relative_label(path)
    invalidate_rag()


def _apply_demo() -> None:
    st.session_state["ui.demo"] = bool(st.session_state.get("w.demo"))
    if st.session_state["ui.demo"]:
        set_index_dir(DEMO_INDEX_DIR)
    invalidate_rag()


def _apply_lang() -> None:
    st.session_state["ui.lang"] = LANG_LABELS.get(st.session_state.get("w.lang", "Português"), "pt")
    bump_lang_env()
    clear_caches()
    invalidate_rag()


def _reload_index() -> None:
    invalidate_rag()


def _clear_cache() -> None:
    clear_caches()
    invalidate_rag()
    st.toast("Cache limpo", icon=ICONS["limpar"])


def render_sidebar() -> None:
    sync_index_widget()
    with st.sidebar:
        st.title("ZoomRAG")
        index_dir = get_index_dir()
        demo = bool(st.session_state.get("ui.demo"))

        if index_exists(index_dir):
            stats = index_stats(str(index_dir), index_mtime(index_dir))
            st.caption(f"{icon_label('indice', 'Índice')}: {relative_label(index_dir)}")
            left, right = st.columns([1, 1])
            left.metric(icon_label("documentos", "Documentos"), thousands(stats["n_docs"]))
            right.metric(icon_label("entidades", "Entidades"), thousands(stats["n_entities"]))
            left.metric(icon_label("chunks", "Chunks"), thousands(stats["n_chunks"]))
            right.metric(icon_label("tempos", "Idade"), age_label(stats["age_s"]))
        else:
            st.caption(icon_label("aviso", "Nenhum índice carregado"))
            if st.button(
                icon_label("indice", "Ir para Índice"),
                key="w.goto_index_btn",
                use_container_width=True,
            ):
                st.switch_page("streamlit_app/pages/02_indice.py")

        if demo:
            st.warning(
                "Modo demonstração: respostas e rankings não têm valor semântico "
                "(LLM e embeddings simulados)."
            )
        elif not has_api_key():
            st.warning(
                "Sem chave de API: defina OPENROUTER_API_KEY em .streamlit/secrets.toml "
                "ou ative o modo demonstração."
            )

        st.divider()
        options = discover_indexes()
        current = relative_label(index_dir)
        if current not in options:
            options = [current, *options]
        st.selectbox(
            icon_label("indice", "Diretório do índice"),
            options,
            index=options.index(current),
            key="w.index_dir",
            on_change=_apply_index_dir,
        )
        if st.session_state.get("ui.index_error"):
            st.error(st.session_state["ui.index_error"])

        st.toggle(
            icon_label("demo", "Demonstração (sem API)"),
            value=demo,
            key="w.demo",
            on_change=_apply_demo,
            help="Usa LLM e embeddings simulados determinísticos; nenhuma chamada de rede.",
        )
        lang_label = next((k for k, v in LANG_LABELS.items() if v == st.session_state.get("ui.lang", "pt")), "Português")
        st.selectbox(
            icon_label("idioma", "Idioma do NER/resposta"),
            list(LANG_LABELS),
            index=list(LANG_LABELS).index(lang_label),
            key="w.lang",
            on_change=_apply_lang,
            help="Trocar o idioma depois de indexar pode degradar o casamento de entidades.",
        )

        row = st.columns(2)
        row[0].button(
            icon_label("recarregar", "Recarregar"),
            on_click=_reload_index,
            use_container_width=True,
            key="w.reload_btn",
        )
        row[1].button(
            icon_label("limpar", "Limpar cache"),
            on_click=_clear_cache,
            use_container_width=True,
            key="w.clear_btn",
        )

        st.divider()
        cfg = get_cfg()
        st.caption(icon_label("modelos", "Modelos"))
        st.caption(f"embed: {cfg.embed_model}")
        st.caption(f"ner: {cfg.ner_model}")
        st.caption(f"resp: {cfg.answer_model}")


def api_actions_disabled() -> tuple[bool, str | None]:
    """Ações que chamam a API ficam desabilitadas sem chave e fora do demo (§7)."""
    if st.session_state.get("ui.demo") or has_api_key():
        return False, None
    return True, "Defina OPENROUTER_API_KEY em .streamlit/secrets.toml"
