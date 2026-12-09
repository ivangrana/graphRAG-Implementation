"""Entrypoint da interface Streamlit do ZoomRAG."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit_app.components.sidebar import render_sidebar  # noqa: E402
from streamlit_app.settings import ICONS, bootstrap_api_key  # noqa: E402
from streamlit_app.state import bump_lang_env, init_state, render_flash  # noqa: E402

st.set_page_config(
    page_title="ZoomRAG",
    page_icon=ICONS["consulta"],
    layout="wide",
)

init_state()
bump_lang_env()
bootstrap_api_key(bool(st.session_state.get("ui.demo")))
render_sidebar()
render_flash()

pages = [
    st.Page(
        "streamlit_app/pages/01_consulta.py",
        title="Consulta",
        icon=ICONS["consulta"],
        default=True,
    ),
    st.Page("streamlit_app/pages/02_indice.py", title="Índice", icon=ICONS["indice"]),
    st.Page(
        "streamlit_app/pages/03_configuracao.py",
        title="Configuração",
        icon=ICONS["configuracao"],
    ),
    st.Page("streamlit_app/pages/04_avaliacao.py", title="Avaliação", icon=ICONS["avaliacao"]),
    st.Page("streamlit_app/pages/05_explorar.py", title="Explorar", icon=ICONS["explorar"]),
]

st.navigation(pages).run()
