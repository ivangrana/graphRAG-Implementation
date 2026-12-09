"""Página Configuração: formulário completo de `ZoomRAGConfig` (§10)."""
from __future__ import annotations

import streamlit as st

from streamlit_app.components.config_form import render_config_form
from streamlit_app.formatting import icon_label

st.title(icon_label("configuracao", "Configuração"))
st.caption(
    "Hiperparâmetros do artigo e ablações da Tabela 4. "
    "Aplicar altera apenas a consulta; parâmetros de índice exigem reconstrução."
)

render_config_form(show_footer=True)
