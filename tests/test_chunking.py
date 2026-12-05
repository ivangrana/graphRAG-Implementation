"""Divisão em sentenças (§5.2 passo 7)."""
from __future__ import annotations

from zoomrag.chunking import split_sentences


def test_splits_and_keeps_order():
    text = "Alice visited Paris. The trip was long! Did she enjoy it? Yes."
    sents = split_sentences(text)
    assert len(sents) == 4
    assert sents[0].startswith("Alice")
    assert sents[-1] == "Yes."


def test_empty():
    assert split_sentences("") == []
    assert split_sentences("   ") == []
