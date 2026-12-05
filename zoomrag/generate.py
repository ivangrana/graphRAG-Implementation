"""Geração de resposta CoT com o prompt da Fig. 7 (§11.2, §9)."""
from __future__ import annotations

from .llm import LLMClient

SYSTEM_PROMPT = """You are an advanced reading comprehension assistant.
When answering, follow this exact structure:
1. Start with "Thought:"
   - In this section, you must perform full reasoning and analysis.
   - You may explain how the context leads to the answer.
   - This part can be long or short, but must reflect your reasoning.
2. Then output "Answer:"
   - This MUST follow strict rules:
     • Use ONLY the provided context.
     • NO extra words, NO explanation, NO prefixes besides "Answer:".
     • If the question asks for name/date/place → return the exact item only.
     • If yes/no → return "yes" or "no".
     • If comparison → output only the correct entity.
   - The answer must be concise and minimal, exactly like the examples.
The "Thought:" section is for reasoning.
The "Answer:" section must be concise and precise."""

USER_TEMPLATE = """Context: {context}
Question: {question}
Thought:"""


def build_context(chunk_texts: list[str], doc_titles: list[str]) -> str:
    """Contexto: cada chunk formatado com o título do documento, unido por
    quebras de linha (§9)."""
    return "\n".join(f"{title}: {text}" for title, text in zip(doc_titles, chunk_texts))


def parse_answer(raw: str) -> str:
    """Extrai o texto depois do último `Answer:` (§9)."""
    idx = raw.rfind("Answer:")
    if idx == -1:
        return raw.strip()
    return raw[idx + len("Answer:") :].strip()


def generate_answer(
    llm: LLMClient,
    query: str,
    context: str,
    model: str,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=query)},
    ]
    raw = llm.complete(messages, model=model, temperature=0.0)
    return parse_answer(raw)
