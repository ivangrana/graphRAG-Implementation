"""Helpers compartilhados pelas páginas (carregamento do índice ativo)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from zoomrag import ZoomRAG, ZoomRAGConfig

from .services import get_rag, index_cfg_digest, index_mtime
from .settings import ICONS, has_api_key
from .state import get_cfg, get_index_dir, index_exists, load_cfg_for, read_index_config

NO_INDEX_MESSAGE = "Nenhum índice disponível. Construa um na página Índice."


def load_rag(show_missing: bool = True) -> ZoomRAG | None:
    """Carrega o índice ativo via cache; devolve None quando não há índice."""
    index_dir = get_index_dir()
    if not index_exists(index_dir):
        if show_missing:
            st.info(ICONS["info"] + " " + NO_INDEX_MESSAGE)
        return None
    rag, messages = get_rag(
        str(index_dir),
        index_mtime(index_dir),
        index_cfg_digest(read_index_config(index_dir)),
        bool(st.session_state.get("ui.demo")),
        int(st.session_state.get("ui.rag_token", 0)),
    )
    for message in messages:
        st.warning(ICONS["aviso"] + " " + message)
    return rag


def api_blocked() -> bool:
    """True quando a ação exige rede e não há chave nem modo demo."""
    return not (st.session_state.get("ui.demo") or has_api_key())


def blocked_help() -> str | None:
    if api_blocked():
        return "Defina OPENROUTER_API_KEY em .streamlit/secrets.toml"
    return None


def active_query_cfg(index_dir: Path) -> ZoomRAGConfig:
    """Configuração de consulta com os parâmetros de índice herdados do disco."""
    return load_cfg_for(index_dir, get_cfg())[0]
