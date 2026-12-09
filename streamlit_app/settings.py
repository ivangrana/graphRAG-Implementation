"""Constantes globais, ícones Material Symbols e resolução da chave de API."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_INDEX_DIR = "index"
DEMO_INDEX_DIR = "data/demo_index"
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
FAQUAD_DIR = DATA_DIR / "faquad"
RUNS_DIR = DATA_DIR / "ui_runs"
FAQUAD_SOURCE = PROJECT_ROOT / "faquad_train.json"

MAX_CORPUS_TEXT = 100_000
MAX_QUESTIONS = 512
MAX_SEARCH_RESULTS = 200

ICONS: dict[str, str] = {
    # páginas
    "consulta": ":material/search:",
    "indice": ":material/folder_open:",
    "configuracao": ":material/settings:",
    "avaliacao": ":material/monitoring:",
    "explorar": ":material/manage_search:",
    # dados
    "documentos": ":material/description:",
    "entidades": ":material/label:",
    "chunks": ":material/content_cut:",
    "tempos": ":material/timer:",
    "raciocinio": ":material/psychology:",
    "historico": ":material/history:",
    "resposta": ":material/forum:",
    "pergunta": ":material/help:",
    "modelos": ":material/tune:",
    "demo": ":material/science:",
    "idioma": ":material/translate:",
    "comparar": ":material/compare_arrows:",
    "lote": ":material/format_list_bulleted:",
    # estados
    "ok": ":material/check_circle:",
    "aviso": ":material/warning:",
    "erro": ":material/error:",
    "info": ":material/info:",
    # ações
    "recarregar": ":material/refresh:",
    "limpar": ":material/cleaning_services:",
    "construir": ":material/build:",
    "enviar": ":material/upload_file:",
    "adicionar": ":material/add_circle:",
    "executar": ":material/play_arrow:",
    "baixar": ":material/download:",
    "abrir": ":material/open_in_new:",
    "excluir": ":material/dangerous:",
    "benchmark": ":material/bar_chart:",
}

LANG_LABELS: dict[str, str] = {"Português": "pt", "Inglês": "en"}


class MissingApiKeyError(RuntimeError):
    """Ação exige a API do OpenRouter e nenhuma chave foi configurada."""


class DemoIndexError(RuntimeError):
    """Índice de demonstração aberto fora do modo demonstração."""


def _read_secret(name: str) -> str | None:
    try:
        value = st.secrets[name]
    except Exception:
        return None
    return str(value) if value else None


def bootstrap_api_key(demo: bool) -> None:
    """Exporta a chave de `.streamlit/secrets.toml` para o ambiente sem expô-la."""
    if demo or os.environ.get("OPENROUTER_API_KEY"):
        return
    value = _read_secret("OPENROUTER_API_KEY")
    if value:
        os.environ["OPENROUTER_API_KEY"] = value


def has_api_key() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY"))
