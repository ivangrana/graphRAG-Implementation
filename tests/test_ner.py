"""Testes do NER (Fig. 6), normalização e parsing tolerante (§2.2, §5.2)."""
from __future__ import annotations

import pytest

from tests.fakes import FakeLLM
from zoomrag.ner import normalize_entity, parse_ner_json, run_ner


def test_normalize_entity():
    assert normalize_entity("  The   United  Nations ") == "the united nations"
    assert normalize_entity("Apple Inc.") == "apple inc"
    assert normalize_entity('"Paris".') == "paris"  # pontuação ASCII das pontas
    assert normalize_entity("Ｃａｆé") == "café"  # NFKC


def test_parse_valid():
    ents = parse_ner_json('{"entities": [{"entity": "France"}, {"entity": "UN"}]}')
    assert ents == ["France", "UN"]


def test_parse_strips_markdown_fence():
    raw = "```json\n{\"entities\": [{\"entity\": \"France\"}]}\n```"
    assert parse_ner_json(raw) == ["France"]


def test_parse_ignores_prose_around_json():
    raw = 'Aqui está: {"entities": [{"entity": "France"}]} obrigado'
    assert parse_ner_json(raw) == ["France"]


@pytest.mark.parametrize("bad", ["", "não é json", '{"foo": 1}', '{"entities": "x"}', "{}"])
def test_parse_invalid_returns_none(bad):
    assert parse_ner_json(bad) is None


def test_run_ner_retries_on_invalid_json():
    llm = FakeLLM(fail_json_times=2)
    ents = run_ner(llm, "Alice visited Paris.", model="m")
    assert "Alice" in ents or "Paris" in ents
    assert llm.calls == 3  # 1 chamada + 2 novas tentativas


def test_run_ner_gives_up_after_retries():
    llm = FakeLLM(fail_json_times=10)
    assert run_ner(llm, "Alice visited Paris.", model="m") == []
    assert llm.calls == 3


def test_run_ner_prompt_is_literal_fig6():
    from zoomrag.ner import NER_PROMPT

    assert "United Nations (UN)" in NER_PROMPT
    assert '{"entities": [{"entity": "exact_text"}]}' in NER_PROMPT
