"""Geração de resposta CoT com o prompt da Fig. 7 (§11.2, §9)."""
from __future__ import annotations

import os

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

SYSTEM_PROMPT_PT = """Você é um assistente avançado de compreensão de leitura.
Ao responder, siga esta estrutura exata:
1. Comece com "Thought:"
   - Nesta seção, você deve realizar o raciocínio e a análise completos em português.
   - Explique como o contexto leva à resposta.
   - Esta parte pode ser longa ou curta, mas deve refletir seu raciocínio.
2. Em seguida, escreva "Answer:"
   - Esta seção DEVE seguir regras estritas:
     • Use APENAS o contexto fornecido.
     • SEM palavras extras, SEM explicações, SEM prefixos além de "Answer:".
     • Se a pergunta pedir um nome/data/lugar → retorne apenas o item exato extraído do contexto.
     • Se for uma pergunta de sim/não → retorne "sim" ou "não".
     • Se for uma comparação → retorne apenas a entidade correta.
   - A resposta final após "Answer:" deve ser em português, concisa e minimalista.
A seção "Thought:" é para o raciocínio.
A seção "Answer:" deve ser concisa e precisa."""

USER_TEMPLATE_PT = """Contexto: {context}
Pergunta: {question}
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


def split_cot(raw: str) -> tuple[str, str]:
    """Devolve (thought, answer) a partir da saída Thought:/Answer: (§13.2 da spec da UI)."""
    idx = raw.rfind("Answer:")
    if idx == -1:
        return raw.strip(), raw.strip()
    thought = raw[:idx].removeprefix("Thought:").strip()
    return thought, raw[idx + len("Answer:") :].strip()


def generate_answer_raw(
    llm: LLMClient,
    query: str,
    context: str,
    model: str,
    system_prompt: str | None = None,
    user_template: str | None = None,
) -> str:
    """Saída integral do modelo (Thought: + Answer:), sem descartar o raciocínio."""
    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT_PT if os.getenv("ZOOMRAG_LANG") == "pt" else SYSTEM_PROMPT
    if user_template is None:
        user_template = USER_TEMPLATE_PT if os.getenv("ZOOMRAG_LANG") == "pt" else USER_TEMPLATE
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_template.format(context=context, question=query)},
    ]
    return llm.complete(messages, model=model, temperature=0.0)


def generate_answer(
    llm: LLMClient,
    query: str,
    context: str,
    model: str,
    system_prompt: str | None = None,
    user_template: str | None = None,
) -> str:
    raw = generate_answer_raw(llm, query, context, model, system_prompt, user_template)
    return parse_answer(raw)