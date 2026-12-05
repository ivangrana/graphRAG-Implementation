"""Divisão de documentos em chunks de sentenças (§5.2 passo 7)."""
from __future__ import annotations


def split_sentences(text: str) -> list[str]:
    """Divide em sentenças mantendo a ordem (posição = índice temporal)."""
    text = text.strip()
    if not text:
        return []
    try:
        import pysbd
    except ImportError:
        import nltk

        return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
    seg = pysbd.Segmenter(language="en", clean=False)
    return [s.strip() for s in seg.segment(text) if s.strip()]
