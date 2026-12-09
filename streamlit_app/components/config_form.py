"""Formulário de `ZoomRAGConfig` reutilizado na Configuração e no Índice (§10)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from zoomrag import ZoomRAGConfig

from ..formatting import icon_label
from ..settings import ICONS
from ..state import INDEX_KEYS, get_cfg, get_index_dir, index_exists, read_index_config, set_cfg

FIELD_HELP: dict[str, str] = {
    "alpha": "Probabilidade de reinício do passeio grosso do DocZoom.",
    "num_iters": "T: número fixo de iterações do passeio grosso (não roda até convergir).",
    "top_k_docs": "K: documentos levados ao ChunkZoom em cada consulta.",
    "sparsify_std_mult": "Mantém entradas acima da média + N desvios por linha (regra padrão 3).",
    "beta": "Probabilidade de reinício do passeio fino do ChunkZoom.",
    "sigma": "Largura da gaussiana temporal do ChunkZoom.",
    "omega": "Mistura entre similaridade temporal e semântica no ChunkZoom.",
    "chunk_keep_ratio": "Fração dos chunks do grafo local mantida após o passeio fino.",
    "chunk_solver": "Forma de resolução do passeio fino: forma fechada (padrão do artigo) ou iterativa.",
    "max_chunks": "Limite absoluto de chunks mantidos; prevalece sobre chunk_keep_ratio.",
    "embed_model": "Identificador do modelo de embeddings no OpenRouter.",
    "ner_model": "Modelo usado para o NER dos documentos e das consultas.",
    "answer_model": "Modelo usado para gerar a resposta final.",
    "embed_batch_size": "Tamanho do lote de textos enviado à API de embeddings.",
    "llm_max_concurrency": "Chamadas paralelas ao LLM (NER, consultas e respostas).",
    "llm_timeout_s": "Tempo limite de cada chamada de geração, em segundos.",
    "query_prefix": "Prefixo aplicado a toda consulta antes do embedding.",
    "passage_prefix": "Prefixo aplicado a todo documento/chunk antes do embedding.",
    "batch_size": "Tamanho de lote do benchmark e da consulta em lote.",
    "device": "Dispositivo de execução das operações numéricas.",
    "use_chunkzoom": "Liga o passo fino (ChunkZoom) sobre os chunks dos top-K documentos.",
    "use_entity_nodes": "Inclui entidades como nós no grafo compartilhado.",
    "use_query_entity_links": "Liga a consulta às entidades reconhecidas no vocabulário.",
    "use_doc_doc_links": "Inclui arestas doc–doc na matriz esparsificada.",
    "use_chunk_semantic": "Usa similaridade semântica nas arestas do grafo local.",
    "use_chunk_temporal": "Usa vizinhança temporal (sentenças vizinhas) no grafo local.",
}

ABLATION_KEYS = [
    "use_chunkzoom",
    "use_entity_nodes",
    "use_query_entity_links",
    "use_doc_doc_links",
    "use_chunk_semantic",
    "use_chunk_temporal",
]

PRESETS: dict[str, dict] = {
    "Padrão do artigo": {},
    "Sem ablações": {key: True for key in ABLATION_KEYS},
    "Só recuperação grossa": {"use_chunkzoom": False},
    "Baseline sem grafo": {"use_entity_nodes": False, "use_doc_doc_links": False},
}


def _idx_diverged(key: str) -> bool:
    index_dir = get_index_dir()
    if not index_exists(index_dir):
        return False
    saved = read_index_config(index_dir)
    return key in saved and saved[key] != getattr(get_cfg(), key)


def _clamp(value, low, high):
    try:
        return min(max(value, low), high)
    except TypeError:
        return low


def _widget_defaults(cfg: ZoomRAGConfig) -> None:
    """Sincroniza os widgets `w.cfg.*` com a configuração atual, sem sobrescrever edições."""
    mapping = {
        "w.cfg.alpha": _clamp(cfg.alpha, 0.0, 1.0),
        "w.cfg.num_iters": _clamp(int(cfg.num_iters), 1, 50),
        "w.cfg.top_k_docs": _clamp(int(cfg.top_k_docs), 1, 100),
        "w.cfg.sparsify_std_mult": _clamp(float(cfg.sparsify_std_mult), 0.0, 10.0),
        "w.cfg.beta": _clamp(cfg.beta, 0.0, 1.0),
        "w.cfg.sigma": _clamp(float(cfg.sigma), 0.01, 10.0),
        "w.cfg.omega": _clamp(cfg.omega, 0.0, 1.0),
        "w.cfg.chunk_keep_ratio": _clamp(cfg.chunk_keep_ratio, 0.1, 1.0),
        "w.cfg.chunk_solver": cfg.chunk_solver,
        "w.cfg.max_chunks_none": cfg.max_chunks is None,
        "w.cfg.max_chunks": _clamp(int(cfg.max_chunks or 10), 1, 100_000),
        "w.cfg.embed_model": cfg.embed_model,
        "w.cfg.ner_model": cfg.ner_model,
        "w.cfg.answer_model": cfg.answer_model,
        "w.cfg.embed_batch_size": _clamp(int(cfg.embed_batch_size), 1, 256),
        "w.cfg.llm_max_concurrency": _clamp(int(cfg.llm_max_concurrency), 1, 256),
        "w.cfg.llm_timeout_s": _clamp(float(cfg.llm_timeout_s), 5.0, 600.0),
        "w.cfg.query_prefix": cfg.query_prefix,
        "w.cfg.passage_prefix": cfg.passage_prefix,
        "w.cfg.batch_size": _clamp(int(cfg.batch_size), 1, 512),
        "w.cfg.device": cfg.device,
        **{f"w.cfg.{key}": getattr(cfg, key) for key in ABLATION_KEYS},
    }
    for widget_key, value in mapping.items():
        if widget_key not in st.session_state:
            st.session_state[widget_key] = value


def _apply_preset() -> None:
    preset = PRESETS[st.session_state.get("w.cfg.preset", "Padrão do artigo")]
    for key, value in preset.items():
        st.session_state[f"w.cfg.{key}"] = value


def _load_config_upload() -> None:
    uploaded = st.session_state.get("w.cfg.upload")
    if not uploaded:
        return
    try:
        data = json.loads(uploaded.getvalue().decode("utf-8"))
        cfg = ZoomRAGConfig.from_dict(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        st.session_state["ui.cfg_error"] = f"config.json inválido: {exc}"
        return
    st.session_state["ui.cfg_error"] = None
    set_cfg(cfg)
    for key in list(st.session_state):
        if key.startswith("w.cfg.") and key != "w.cfg.upload":
            del st.session_state[key]
    st.session_state["ui.cfg_loaded"] = True


def validate_cfg(cfg: ZoomRAGConfig) -> list[str]:
    """Validação antes de aplicar, reutilizada por upload e coleta do formulário (§10)."""
    errors: list[str] = []
    if not 0.0 <= cfg.alpha <= 1.0:
        errors.append("alpha deve estar entre 0 e 1.")
    if not 0.0 <= cfg.beta <= 1.0:
        errors.append("beta deve estar entre 0 e 1.")
    if not 0.0 <= cfg.omega <= 1.0:
        errors.append("omega deve estar entre 0 e 1.")
    if not 0.1 <= cfg.chunk_keep_ratio <= 1.0:
        errors.append("chunk_keep_ratio deve estar entre 0,1 e 1,0.")
    if cfg.sigma <= 0:
        errors.append("sigma deve ser maior que zero.")
    if cfg.top_k_docs < 1:
        errors.append("top_k_docs deve ser pelo menos 1.")
    if cfg.num_iters < 1:
        errors.append("num_iters deve ser pelo menos 1.")
    if not cfg.embed_model:
        errors.append("embed_model não pode ficar vazio.")
    if not cfg.ner_model:
        errors.append("ner_model não pode ficar vazio.")
    if not cfg.answer_model:
        errors.append("answer_model não pode ficar vazio.")
    if cfg.sparsify_std_mult < 0:
        errors.append("sparsify_std_mult não pode ser negativo.")
    if cfg.max_chunks is not None and cfg.max_chunks < 1:
        errors.append("max_chunks deve ser pelo menos 1 ou vazio.")
    return errors


def collect_config() -> tuple[ZoomRAGConfig, list[str]]:
    """Lê os widgets e valida; devolve (cfg, erros) — §10."""
    state = st.session_state
    max_chunks = None if state.get("w.cfg.max_chunks_none", True) else int(state.get("w.cfg.max_chunks", 10))
    cfg = ZoomRAGConfig(
        alpha=float(state.get("w.cfg.alpha", 0.8)),
        num_iters=int(state.get("w.cfg.num_iters", 5)),
        top_k_docs=int(state.get("w.cfg.top_k_docs", 10)),
        sparsify_std_mult=float(state.get("w.cfg.sparsify_std_mult", 3.0)),
        beta=float(state.get("w.cfg.beta", 0.9)),
        sigma=float(state.get("w.cfg.sigma", 1.0)),
        omega=float(state.get("w.cfg.omega", 0.5)),
        chunk_keep_ratio=float(state.get("w.cfg.chunk_keep_ratio", 0.7)),
        chunk_solver=state.get("w.cfg.chunk_solver", "closed_form"),
        max_chunks=max_chunks,
        embed_model=str(state.get("w.cfg.embed_model", "")).strip(),
        embed_batch_size=int(state.get("w.cfg.embed_batch_size", 128)),
        query_prefix=str(state.get("w.cfg.query_prefix", "")),
        passage_prefix=str(state.get("w.cfg.passage_prefix", "")),
        ner_model=str(state.get("w.cfg.ner_model", "")).strip(),
        answer_model=str(state.get("w.cfg.answer_model", "")).strip(),
        llm_max_concurrency=int(state.get("w.cfg.llm_max_concurrency", 8)),
        llm_timeout_s=float(state.get("w.cfg.llm_timeout_s", 60.0)),
        batch_size=int(state.get("w.cfg.batch_size", 64)),
        device=state.get("w.cfg.device", "cpu"),
        **{key: bool(state.get(f"w.cfg.{key}", True)) for key in ABLATION_KEYS},
    )
    return cfg, validate_cfg(cfg)


def render_config_form(*, show_footer: bool = True) -> ZoomRAGConfig | None:
    """Renderiza as abas de configuração; devolve a config aplicada, se houver."""
    stored = get_cfg()
    stored_errors = validate_cfg(stored)
    _widget_defaults(stored)
    for message in stored_errors:
        st.error(icon_label("erro", message))
    if st.session_state.pop("ui.cfg_loaded", False):
        st.success("Configuração carregada do arquivo.")
    if st.session_state.get("ui.cfg_error"):
        st.error(st.session_state["ui.cfg_error"])

    tabs = st.tabs(["DocZoom", "ChunkZoom", "Modelos", "Avaliação", "Ablações"])

    with tabs[0]:
        if _idx_diverged("sparsify_std_mult"):
            st.warning(icon_label("aviso", "sparsify_std_mult exige reconstrução do índice."))
        st.slider(
            icon_label("configuracao", "alpha (reinício do passeio grosso)"),
            0.0, 1.0, step=0.05, key="w.cfg.alpha", help=FIELD_HELP["alpha"],
        )
        st.number_input(
            icon_label("configuracao", "num_iters (T)"),
            1, 50, key="w.cfg.num_iters", help=FIELD_HELP["num_iters"],
        )
        st.number_input(
            icon_label("configuracao", "top_k_docs (K)"),
            1, 100, key="w.cfg.top_k_docs", help=FIELD_HELP["top_k_docs"],
        )
        st.number_input(
            icon_label("configuracao", "sparsify_std_mult"),
            0.0, 10.0, step=0.1, key="w.cfg.sparsify_std_mult",
            help=FIELD_HELP["sparsify_std_mult"],
        )

    with tabs[1]:
        st.slider(
            icon_label("configuracao", "beta (reinício do passeio fino)"),
            0.0, 1.0, step=0.05, key="w.cfg.beta", help=FIELD_HELP["beta"],
        )
        st.number_input(
            icon_label("configuracao", "sigma"),
            0.01, 10.0, step=0.01, key="w.cfg.sigma", help=FIELD_HELP["sigma"],
        )
        st.slider(
            icon_label("configuracao", "omega"),
            0.0, 1.0, step=0.05, key="w.cfg.omega", help=FIELD_HELP["omega"],
        )
        st.slider(
            icon_label("configuracao", "chunk_keep_ratio"),
            0.1, 1.0, step=0.05, key="w.cfg.chunk_keep_ratio",
            help=FIELD_HELP["chunk_keep_ratio"],
        )
        st.selectbox(
            icon_label("configuracao", "chunk_solver"),
            ["closed_form", "iterative"], key="w.cfg.chunk_solver",
            help=FIELD_HELP["chunk_solver"],
        )
        st.checkbox(
            icon_label("configuracao", "Sem limite de chunks"),
            key="w.cfg.max_chunks_none", help=FIELD_HELP["max_chunks"],
        )
        st.number_input(
            icon_label("configuracao", "max_chunks"),
            1, 100_000, key="w.cfg.max_chunks",
            disabled=st.session_state.get("w.cfg.max_chunks_none", True),
            help=FIELD_HELP["max_chunks"],
        )
        if st.session_state.get("w.cfg.chunk_solver") == "iterative":
            st.info("A forma fechada (`closed_form`) é o padrão do artigo; a iterativa converge para o mesmo ponto.")
        if (
            st.session_state.get("w.cfg.chunk_keep_ratio", 0.7) >= 1.0
            and not st.session_state.get("w.cfg.max_chunks_none", True)
        ):
            st.warning("Com chunk_keep_ratio = 1,0 o valor de max_chunks prevalece.")

    with tabs[2]:
        for key in ("embed_model", "ner_model"):
            if _idx_diverged(key):
                st.warning(icon_label("aviso", f"{key} exige reconstrução do índice."))
        st.text_input(
            icon_label("modelos", "embed_model"), key="w.cfg.embed_model",
            help=FIELD_HELP["embed_model"],
        )
        st.text_input(
            icon_label("modelos", "ner_model"), key="w.cfg.ner_model", help=FIELD_HELP["ner_model"],
        )
        st.text_input(
            icon_label("modelos", "answer_model"), key="w.cfg.answer_model",
            help=FIELD_HELP["answer_model"],
        )
        st.number_input(
            icon_label("modelos", "embed_batch_size"),
            1, 256, key="w.cfg.embed_batch_size", help=FIELD_HELP["embed_batch_size"],
        )
        st.number_input(
            icon_label("modelos", "llm_max_concurrency"),
            1, 256, key="w.cfg.llm_max_concurrency", help=FIELD_HELP["llm_max_concurrency"],
        )
        st.number_input(
            icon_label("modelos", "llm_timeout_s"),
            5.0, 600.0, step=5.0, key="w.cfg.llm_timeout_s", help=FIELD_HELP["llm_timeout_s"],
        )
        for key in ("query_prefix", "passage_prefix"):
            if _idx_diverged(key):
                st.warning(icon_label("aviso", f"{key} exige reconstrução do índice."))
        st.text_input(
            icon_label("configuracao", "query_prefix"), key="w.cfg.query_prefix",
            help=FIELD_HELP["query_prefix"],
        )
        st.text_input(
            icon_label("configuracao", "passage_prefix"), key="w.cfg.passage_prefix",
            help=FIELD_HELP["passage_prefix"],
        )

    with tabs[3]:
        st.number_input(
            icon_label("avaliacao", "batch_size"), 1, 512, key="w.cfg.batch_size",
            help=FIELD_HELP["batch_size"],
        )
        st.selectbox(
            icon_label("avaliacao", "device"), ["cpu"], key="w.cfg.device",
            help="GPU exige instalar o extra `gpu` do projeto.",
        )

    with tabs[4]:
        st.caption(
            "Cada ablação desliga um componente do método (Tabela 4). "
            "'Reconstrói?' indica parâmetros gravados no índice."
        )
        for key in ABLATION_KEYS:
            st.toggle(
                icon_label("configuracao", key),
                key=f"w.cfg.{key}",
                help=FIELD_HELP[key],
            )
            st.caption(
                "Reconstrói o índice." if key in INDEX_KEYS else "Aplicável a índice existente."
            )

    cfg, errors = collect_config()
    if errors:
        for message in errors:
            st.error(icon_label("erro", message))
        return None
    if not show_footer:
        return cfg

    render_config_footer(cfg)
    return None


def render_config_footer(cfg: ZoomRAGConfig) -> None:
    st.divider()
    left, right = st.columns(2)
    with left:
        st.selectbox(
            icon_label("configuracao", "Presets"),
            list(PRESETS), key="w.cfg.preset", on_change=_apply_preset,
        )
        st.file_uploader(
            icon_label("enviar", "Carregar config.json"),
            type=["json"], key="w.cfg.upload", on_change=_load_config_upload,
        )
    with right:
        if st.button(
            icon_label("ok", "Aplicar (só consulta)"),
            key="w.cfg.apply",
            use_container_width=True,
        ):
            set_cfg(cfg)
            from ..services import clear_caches

            clear_caches()
            st.toast("Configuração de consulta aplicada", icon=ICONS["ok"])
        st.download_button(
            icon_label("baixar", "Baixar config.json"),
            data=json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="config.json",
            mime="application/json",
            key="w.cfg.download",
            use_container_width=True,
        )
    render_config_diff(cfg)


def render_config_diff(cfg: ZoomRAGConfig) -> None:
    index_dir = get_index_dir()
    if not index_exists(index_dir):
        st.caption("Sem índice carregado: o diff índice × consulta aparece quando houver um.")
        return
    saved = read_index_config(index_dir)
    rows = []
    for key in sorted(cfg.to_dict()):
        current = getattr(cfg, key)
        stored = saved.get(key)
        rows.append(
            {
                "parâmetro": key,
                "valor atual": current,
                "valor do índice": stored if key in saved else "—",
                "reconstrói?": "sim" if key in INDEX_KEYS else "não",
                "igual?": "sim" if stored == current else "não",
            }
        )
    st.markdown(f"#### {icon_label('comparar', 'Resumo da configuração')}")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    divergent = [
        (row["parâmetro"], row["valor do índice"], row["valor atual"])
        for row in rows
        if row["reconstrói?"] == "sim" and row["igual?"] == "não"
    ]
    if divergent:
        st.warning(
            icon_label(
                "aviso",
                "Parâmetros de índice divergentes: "
                + "; ".join(f"{k}: índice={old!r}, pedido={new!r}" for k, old, new in divergent),
            )
        )
        if st.button(icon_label("construir", "Ir para Índice e reconstruir"), key="w.cfg.goto_index"):
            st.switch_page("streamlit_app/pages/02_indice.py")


def render_index_diff_warning(diverged: dict, *, allow_rebuild: bool = True) -> None:
    if not diverged:
        return
    parts = "; ".join(
        f"{key}: índice={saved!r}, pedido={requested!r}"
        for key, (saved, requested) in diverged.items()
    )
    st.warning(icon_label("aviso", f"Parâmetros de índice divergentes — {parts}"))
    if not allow_rebuild:
        st.caption(
            "O índice não é reconstruído automaticamente: ajuste os valores em Configuração "
            "e construa um novo índice abaixo."
        )
        return
    if st.button(icon_label("construir", "Ir para Índice e reconstruir"), key="w.idx.rebuild_from_diff"):
        st.switch_page("streamlit_app/pages/02_indice.py")
