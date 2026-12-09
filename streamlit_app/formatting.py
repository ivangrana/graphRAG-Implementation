"""Formatação pt-BR, rótulos de tempo e tradução de erros para o usuário."""
from __future__ import annotations

import json
import unicodedata


from .settings import ICONS

TIMING_LABELS: dict[str, str] = {
    "ner_s": "NER da consulta",
    "embed_s": "Embedding da consulta",
    "links_s": "Ligações da consulta",
    "global_walk_s": "Passeio global (DocZoom)",
    "local_graph_s": "Montagem do grafo local",
    "local_walk_s": "Passeio local (ChunkZoom)",
}


def icon_label(key: str, text: str) -> str:
    return f"{ICONS[key]} {text}"


def score(value: float) -> str:
    return f"{float(value):.4f}"


def thousands(value: int | float) -> str:
    return f"{int(value):,}".replace(",", ".")


def seconds_label(seconds: float) -> str:
    return f"{float(seconds):.2f} s"


def truncate(text: str, limit: int = 240) -> str:
    text = " ".join(str(text).split()) if "\n" in text else str(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def age_label(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 60:
        return "agora"
    if seconds < 3600:
        return f"há {int(seconds // 60)} min"
    if seconds < 86400:
        return f"há {int(seconds // 3600)} h"
    return f"há {int(seconds // 86400)} dias"


def human_size(n_bytes: float) -> str:
    value = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def slug(text: str, limit: int = 40) -> str:
    base = "".join(c if c.isalnum() or c in "-_" else "-" for c in normalize(text))
    return base.strip("-")[:limit] or "resultado"


def friendly_error(exc: BaseException, index_dir: str | None = None) -> tuple[str, str]:
    """Mapeia a exceção em (mensagem para o usuário, dica de ação) — §14."""
    context = f" (índice: {index_dir})" if index_dir else ""
    name = type(exc).__name__
    text = str(exc)

    if isinstance(exc, KeyError) and "OPENROUTER_API_KEY" in str(exc):
        return (
            "Chave de API ausente.",
            "Defina OPENROUTER_API_KEY em .streamlit/secrets.toml.",
        )
    if isinstance(exc, FileNotFoundError) or "config.json" in text:
        return (
            f"Nenhum índice em {index_dir or '—'}.",
            "Construa um índice na página Índice.",
        )
    if isinstance(exc, ValueError) and "embed_model" in text:
        return (
            "Índice incompatível com o modelo de embedding.",
            f"{text} Reconstrua ou selecione outro índice.",
        )
    if isinstance(exc, json.JSONDecodeError) or (
        isinstance(exc, ValueError) and "npz" in text
    ) or (isinstance(exc, OSError) and index_dir and str(index_dir) in text):
        return (
            f"Índice corrompido ou incompleto em {index_dir or '—'}.",
            "Apague o diretório e reconstrua o índice.",
        )
    if name in {"APIStatusError", "APIConnectionError"}:
        return (
            "Provedor sobrecarregado ou inacessível.",
            "Tente novamente em alguns segundos; o núcleo já faz 6 tentativas.",
        )
    if name in {"APITimeoutError", "TimeoutError"}:
        return (
            "A geração excedeu o tempo limite.",
            "Aumente llm_timeout_s na página Configuração.",
        )
    if isinstance(exc, RuntimeError) and "tentativas" in text:
        return (
            "Provedor sobrecarregado: tentativas esgotadas.",
            "Tente novamente em alguns segundos.",
        )
    if isinstance(exc, PermissionError):
        return (
            "Sem permissão para ler ou gravar o arquivo.",
            "Verifique as permissões do diretório do projeto.",
        )
    return (
        f"Falha inesperada ao executar a operação{context}.",
        "Veja os detalhes técnicos e tente novamente.",
    )
