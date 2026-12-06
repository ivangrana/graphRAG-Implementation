"""Métricas de avaliação (§12): EM, F1 (normalização SQuAD), recall de evidência e RTPQ."""
from __future__ import annotations

import os
import re
import string
import unicodedata
from collections import Counter

import numpy as np

_EXTRA_PUNCT = "“”‘’–—«»…"
_PUNCT_TABLE = str.maketrans("", "", string.punctuation + _EXTRA_PUNCT)


def squad_normalize(text: str, lang: str | None = None) -> str:
    """Minúsculas; remover pontuação e artigos; colapsar espaços (§12)."""
    effective_lang = lang if lang is not None else os.getenv("ZOOMRAG_LANG", "en")
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.translate(_PUNCT_TABLE)
    if effective_lang == "pt":
        text = re.sub(r"\b(o|a|os|as|um|uma|uns|umas)\b", " ", text)
    else:
        text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(squad_normalize(prediction) == squad_normalize(ground_truth))


def token_f1(prediction: str, ground_truth: str) -> float:
    pred = squad_normalize(prediction).split()
    gold = squad_normalize(ground_truth).split()
    if not pred or not gold:
        return float(pred == gold)
    num_same = sum((Counter(pred) & Counter(gold)).values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred)
    recall = num_same / len(gold)
    return 2 * precision * recall / (precision + recall)


def best_over_answers(prediction: str, ground_truths: list[str]) -> tuple[float, float]:
    """EM/F1 melhores entre as respostas gold aceitas."""
    return (
        max((exact_match(prediction, g) for g in ground_truths), default=0.0),
        max((token_f1(prediction, g) for g in ground_truths), default=0.0),
    )


def evidence_recall(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    """Fração das passagens de suporte gold presentes nos recuperados (§12)."""
    if not gold_ids:
        return 0.0
    hit = set(retrieved_ids) & set(gold_ids)
    return len(hit) / len(gold_ids)


def rtpq_summary(timings_s: list[float]) -> dict[str, float]:
    """RTPQ: média, P95 e P99 do tempo de recuperação por consulta (§12)."""
    if not timings_s:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0}
    a = np.asarray(timings_s, dtype=float)
    return {
        "mean": float(a.mean()),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
    }