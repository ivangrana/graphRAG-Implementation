"""NER via LLM com o prompt da Fig. 6 (§11.1) e normalização de entidades (§5.2)."""
from __future__ import annotations

import json
import re
import string
import unicodedata

from .llm import LLMClient

NER_PROMPT = """You are a professional Named Entity Recognition system. Please analyze the text, perform Named Entity Recognition, extract the key entities, and minimize the extraction of irrelevant ones. Follow the rules below when analyzing and extracting entities from the input text. Do not output in markdown codeblock.
Extraction Rules:
1. Return strictly formatted JSON
2. Extract only proper nouns and named entities, avoiding generic or common terms
3. Perform entity disambiguation:
- If multiple mentions refer to the same real-world entity, recognize them as referring to the same entity and ensure that they are represented by the same standardized entity name
- If one entity has a commonly used abbreviation, make sure to use both the full name and the abbreviation
- For example, if the text mentions "United Nations" and "UN", recognize that both refer to the same entity and extract only "United Nations (UN)"
- Similarly, if the text contains "Apple" and "Apple Inc.", recognize that both refer to the same entity and standardize to "Apple Inc."
4. Handle compound names appropriately:
- Treat meaningful multi-part entity names as a single entity (e.g., "Theodred II (Bishop of Elmham)" should be treated as one entity)
- Remove non-essential qualifiers when they do not contribute to the identity of the entity (e.g., "Lothair I of the Franks" -> "Lothair I")
5. Handle nested entities (e.g., "University of California, Berkeley" contains "California" and "Berkeley" but should be treated as a single organization)
6. Do not extract:
- Common nouns that aren't proper names
- Generic time references (unless they're specific named periods, e.g., "Renaissance")
- Pronouns and other referring expressions
7. For entities with different names/spellings in the text, standardize to the most formal or complete version
Output Format:
{"entities": [{"entity": "exact_text"}]}
Passage: {text}"""


def normalize_entity(name: str) -> str:
    """Chave do vocabulário: NFKC, minúsculas, espaços colapsados,
    pontuação removida das pontas (§5.2 passo 1)."""
    s = unicodedata.normalize("NFKC", name).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(string.punctuation).strip()


def normalize_text_for_matching(text: str) -> str:
    """Normalização usada para casar entidades no texto de sentenças (§5.2 passo 7)."""
    s = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", s).strip()


def parse_ner_json(raw: str) -> list[str] | None:
    """Parser tolerante (§2.2): remove cercas de markdown, extrai o primeiro
    objeto {...} e valida o campo `entities`. Retorna None se inválido."""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
    except json.JSONDecodeError:
        return None
    entities = obj.get("entities") if isinstance(obj, dict) else None
    if not isinstance(entities, list):
        return None
    out: list[str] = []
    for item in entities:
        if isinstance(item, dict) and isinstance(item.get("entity"), str):
            name = item["entity"].strip()
            if name:
                out.append(name)
        elif isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


def run_ner(
    llm: LLMClient,
    text: str,
    model: str,
    max_retries: int = 2,
) -> list[str]:
    """NER de um texto (Fig. 6): json_mode=True e temperatura 0; até
    `max_retries` novas tentativas quando o JSON vier inválido (§2.2)."""
    # o prompt tem JSON literal com chaves, então não pode passar por .format()
    prompt = NER_PROMPT.replace("{text}", text)
    messages = [{"role": "user", "content": prompt}]
    for _ in range(max_retries + 1):
        raw = llm.complete(messages, model=model, temperature=0.0, json_mode=True)
        entities = parse_ner_json(raw)
        if entities is not None:
            return entities
    return []
