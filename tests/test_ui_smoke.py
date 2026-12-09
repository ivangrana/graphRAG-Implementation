"""Smoke tests da interface Streamlit, sem rede (§17.1)."""
from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.emoji_utils import check, emoji_chars, python_files
from zoomrag import ZoomRAGConfig
from zoomrag.testing import FakeEmbedder, FakeLLM, make_corpus

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
PAGES = [
    "streamlit_app/pages/01_consulta.py",
    "streamlit_app/pages/02_indice.py",
    "streamlit_app/pages/03_configuracao.py",
    "streamlit_app/pages/04_avaliacao.py",
    "streamlit_app/pages/05_explorar.py",
]


def build_demo_index(index_dir: Path) -> None:
    from zoomrag.pipeline import ZoomRAG

    ZoomRAG.build(
        make_corpus(12),
        ZoomRAGConfig(top_k_docs=5),
        FakeLLM(),
        FakeEmbedder(),
        out_dir=index_dir,
    )


def make_app(index_dir: Path, demo: bool = True) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["ui.demo"] = demo
    at.session_state["ui.index_dir"] = str(index_dir)
    at.run()
    return at


def test_app_sobe(tmp_path):
    at = make_app(tmp_path / "demo_index")
    assert not at.exception
    assert at.sidebar.title[0].value == "ZoomRAG"


def test_paginas_sem_excecao(tmp_path):
    build_demo_index(tmp_path / "demo_index")
    at = make_app(tmp_path / "demo_index")
    for page in PAGES:
        at.switch_page(page)
        at.run()
        assert not at.exception, f"{page}: {at.exception}"


def test_consulta_demo_end_to_end(tmp_path):
    build_demo_index(tmp_path / "demo_index")
    at = make_app(tmp_path / "demo_index")
    at.text_input(key="w.query.text").set_value("Who visited Paris?")
    at.get("form_submit_button")[0].click()
    at.run()
    assert not at.exception
    last = at.session_state["ui.last_result"]
    assert last is not None
    assert len(last["docs"]) == 10  # top_k_docs padrão da UI
    assert last["timings"], "tempos por subetapa devem ser expostos"


def test_construir_indice_demo_pela_ui(tmp_path, monkeypatch):
    # Na fonte Demo o destino é sempre PROJECT_ROOT/data/demo_index.
    monkeypatch.setattr("streamlit_app.settings.PROJECT_ROOT", tmp_path)
    target = tmp_path / "data" / "demo_index"
    at = make_app(target)
    at.switch_page("streamlit_app/pages/02_indice.py")
    at.run()
    at.radio(key="w.idx.source").set_value("Demo")
    at.run()
    at.button(key="w.idx.build").click()
    at.run()
    assert not at.exception
    assert (target / "config.json").exists()
    assert at.session_state["ui.index_dir"].endswith("demo_index")
    assert any(metric.value == "12" for metric in at.metric), "sidebar deve refletir o novo índice"


def test_consulta_resposta(tmp_path):
    build_demo_index(tmp_path / "demo_index")
    at = make_app(tmp_path / "demo_index")
    at.radio(key="w.query.mode").set_value("Recuperar + responder")
    at.text_input(key="w.query.text").set_value("Where did Alice go?")
    at.get("form_submit_button")[0].click()
    at.run()
    assert not at.exception
    last = at.session_state["ui.last_result"]
    assert last is not None
    assert last["answer"] == "Paris"
    assert last["raw"].startswith("Thought:")
    assert last["chunks"], "a consulta deve devolver chunks de evidência"
    assert any("Resposta" in block.value for block in at.markdown)


def test_alpha_invalido_bloqueia(tmp_path):
    build_demo_index(tmp_path / "demo_index")
    at = make_app(tmp_path / "demo_index")
    at.session_state["ui.cfg_dict"] = {**ZoomRAGConfig().to_dict(), "alpha": 1.5}
    at.switch_page("streamlit_app/pages/03_configuracao.py")
    at.run()
    assert not at.exception
    assert any("alpha" in error.value for error in at.error)


def test_jsonl_invalido():
    from streamlit_app.services import validate_corpus_text

    result = validate_corpus_text(
        "\n".join(
            [
                json.dumps({"id": "ok", "title": "T", "text": "texto"}),
                "isto não é json",
                json.dumps({"id": "ok", "title": "dup", "text": "x"}),
                json.dumps({"id": "sem_texto"}),
                json.dumps({"title": "sem id", "text": "y"}),
            ]
        )
    )
    assert [doc.id for doc in result["docs"]] == ["ok"]
    assert len(result["errors"]) == 4


def test_sem_emoji():
    files = [ROOT / "app.py", *sorted((ROOT / "streamlit_app").rglob("*.py"))]
    for path in files:
        found = emoji_chars(path.read_text(encoding="utf-8"))
        assert not found, f"{path}: emoji proibido {found}"


def test_icones_centralizados():
    for path in (ROOT / "streamlit_app").rglob("*.py"):
        if path.name == "settings.py":
            continue
        assert ":material/" not in path.read_text(encoding="utf-8"), f"{path}: use ICONS"


def test_guard_helpers():
    assert emoji_chars("texto normal, com acentos e pontuação: ; ·") == []
    assert emoji_chars("🚀") == ["🚀"]
    assert check(python_files([str(ROOT / "app.py")])) == []
