"""Chaves de `st.session_state` e helpers de caminho/configuração.

Regra da §5.1: widgets usam chaves `w.*`; as chaves `ui.*` pertencem ao estado
da aplicação e nunca são passadas como `key=` de widget.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st

from zoomrag import ZoomRAGConfig

from .settings import (
    DEFAULT_INDEX_DIR,
    FAQUAD_DIR,
    FAQUAD_SOURCE,
    PROJECT_ROOT,
    RUNS_DIR,
    UPLOADS_DIR,
)

INDEX_KEYS = {
    "embed_model",
    "query_prefix",
    "passage_prefix",
    "ner_model",
    "sparsify_std_mult",
    "use_entity_nodes",
    "use_doc_doc_links",
}


def init_state() -> None:
    st.session_state.setdefault("ui.index_dir", DEFAULT_INDEX_DIR)
    st.session_state.setdefault("ui.cfg_dict", ZoomRAGConfig().to_dict())
    st.session_state.setdefault("ui.rag_token", 0)
    st.session_state.setdefault("ui.demo", False)
    st.session_state.setdefault("ui.lang", "pt")
    st.session_state.setdefault("ui.history", [])
    st.session_state.setdefault("ui.last_result", None)
    st.session_state.setdefault("ui.bench_run", None)
    st.session_state.setdefault("ui.bench_cancel", False)
    st.session_state.setdefault("ui.flash", [])
    st.session_state.setdefault("ui.loaded_index_dir", None)


def invalidate_rag() -> None:
    st.session_state["ui.rag_token"] = st.session_state.get("ui.rag_token", 0) + 1


def bump_lang_env() -> None:
    os.environ["ZOOMRAG_LANG"] = st.session_state.get("ui.lang", "pt")


def get_cfg() -> ZoomRAGConfig:
    return ZoomRAGConfig.from_dict(st.session_state.get("ui.cfg_dict", {}))


def set_cfg(cfg: ZoomRAGConfig) -> None:
    st.session_state["ui.cfg_dict"] = cfg.to_dict()


def get_index_dir() -> Path:
    value = st.session_state.get("ui.index_dir", DEFAULT_INDEX_DIR)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def set_index_dir(path: Path | str) -> None:
    """Define o índice ativo e agenda a sincronização do widget da barra lateral."""
    label = relative_label(Path(path)) if isinstance(path, Path) else str(path)
    st.session_state["ui.index_dir"] = label
    st.session_state["ui.index_dir_pending"] = label


def sync_index_widget() -> None:
    """Aplica o diretório pendente ao widget — chamado antes do widget existir (§5.1)."""
    pending = st.session_state.pop("ui.index_dir_pending", None)
    if pending is not None:
        st.session_state["w.index_dir"] = pending


def index_exists(index_dir: Path) -> bool:
    return (Path(index_dir) / "config.json").exists()


def flash(kind: str, message: str) -> None:
    """Agenda uma mensagem para o próximo run (sobrevive ao `st.rerun`)."""
    st.session_state.setdefault("ui.flash", []).append([kind, message])


def render_flash() -> None:
    messages = st.session_state.pop("ui.flash", [])
    renderers = {
        "ok": st.success,
        "erro": st.error,
        "aviso": st.warning,
        "info": st.info,
    }
    for kind, message in messages:
        renderers.get(kind, st.info)(message)


def safe_index_dir(raw: str) -> Path:
    """Resolve e valida um caminho de índice (§16): sem `..` e em raízes conhecidas."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Informe um diretório de índice.")
    if ".." in Path(text).parts:
        raise ValueError("Caminho inválido: '..' não é permitido.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    roots = [PROJECT_ROOT.resolve(), Path.home().resolve(), Path(tempfile.gettempdir()).resolve()]
    if not any(resolved == root or root in resolved.parents for root in roots):
        raise ValueError(
            f"Caminho fora das raízes permitidas (projeto, pasta pessoal ou temporários): {resolved}"
        )
    return resolved


def relative_label(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def discover_indexes() -> list[str]:
    """Diretórios com `config.json` até profundidade 2 (§9.1)."""
    found: list[str] = []
    patterns = [PROJECT_ROOT.glob("index*"), PROJECT_ROOT.glob("data/*_index"), PROJECT_ROOT.glob("data/*/*_index")]
    for path in patterns:
        for candidate in path:
            if candidate.is_dir() and (candidate / "config.json").exists():
                found.append(relative_label(candidate))
    return sorted(set(found))


def read_index_config(index_dir: Path) -> dict:
    return json.loads((Path(index_dir) / "config.json").read_text(encoding="utf-8"))


def load_cfg_for(index_dir: Path, ui_cfg: ZoomRAGConfig) -> tuple[ZoomRAGConfig, dict]:
    """Configuração efetiva: parâmetros de índice vêm do `config.json` gravado."""
    saved = read_index_config(index_dir)
    diverged = {
        key: (saved.get(key), getattr(ui_cfg, key))
        for key in sorted(INDEX_KEYS)
        if key in saved and saved[key] != getattr(ui_cfg, key)
    }
    effective = ZoomRAGConfig.from_dict(
        {**ui_cfg.to_dict(), **{k: saved[k] for k in INDEX_KEYS if k in saved}}
    )
    return effective, diverged


def query_cfg(index_dir: Path, ui_cfg: ZoomRAGConfig) -> ZoomRAGConfig:
    """Apenas a configuração de consulta, sobre os parâmetros de índice gravados."""
    return load_cfg_for(index_dir, ui_cfg)[0]


def ensure_data_dirs() -> None:
    for path in (UPLOADS_DIR, FAQUAD_DIR, RUNS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def faquad_paths() -> tuple[Path | None, Path | None]:
    corpus = FAQUAD_DIR / "corpus.jsonl"
    questions = FAQUAD_DIR / "questions.jsonl"
    return (corpus if corpus.exists() else None, questions if questions.exists() else None)


__all__ = [
    "INDEX_KEYS",
    "FAQUAD_SOURCE",
    "bump_lang_env",
    "discover_indexes",
    "ensure_data_dirs",
    "faquad_paths",
    "get_cfg",
    "get_index_dir",
    "index_exists",
    "init_state",
    "invalidate_rag",
    "load_cfg_for",
    "query_cfg",
    "read_index_config",
    "relative_label",
    "safe_index_dir",
    "set_cfg",
]
