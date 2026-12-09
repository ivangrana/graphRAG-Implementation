"""Divisão de documentos em chunks de sentenças (§5.2 passo 7)."""
from __future__ import annotations

import os


def chunk_language() -> str:
    """Idioma da segmentação: `ZOOMRAG_LANG`, com queda para `en` se não suportado."""
    try:
        import pysbd.languages

        codes = pysbd.languages.LANGUAGE_CODES
    except (ImportError, AttributeError):
        return "en"
    code = (os.getenv("ZOOMRAG_LANG") or "en").strip().lower()
    return code if code in codes else "en"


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
    seg = pysbd.Segmenter(language=chunk_language(), clean=False)
    return [s.strip() for s in seg.segment(text) if s.strip()]
