"""Métricas de avaliação (§12)."""
from __future__ import annotations

from zoomrag.eval.metrics import (
    best_over_answers,
    evidence_recall,
    exact_match,
    rtpq_summary,
    squad_normalize,
    token_f1,
)


def test_squad_normalize():
    assert squad_normalize("The Eiffel Tower!") == "eiffel tower"
    assert squad_normalize("  A   B  C ") == "b c"


def test_em():
    assert exact_match("Paris", "paris") == 1.0
    assert exact_match("Paris is great", "paris") == 0.0


def test_f1():
    assert token_f1("paris france", "paris") == 2 * (1 / 2 * 1) / (1 / 2 + 1)
    assert token_f1("paris", "rome") == 0.0


def test_best_over_answers():
    em, f1 = best_over_answers("Paris", ["Rome", "Paris"])
    assert em == 1.0 and f1 == 1.0


def test_evidence_recall():
    assert evidence_recall(["a", "b"], ["b", "c"]) == 0.5
    assert evidence_recall([], ["b"]) == 0.0
    assert evidence_recall(["a"], []) == 0.0


def test_rtpq_summary():
    s = rtpq_summary([0.1, 0.2, 0.3, 0.4, 0.5])
    assert s["mean"] == 0.3
    assert s["p95"] >= s["mean"]
    assert rtpq_summary([]) == {"mean": 0.0, "p95": 0.0, "p99": 0.0}
