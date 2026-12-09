"""Gera corpus.jsonl e questions.jsonl do HotpotQA (perguntas bridge) para o ZoomRAG."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara recorte multi-hop do HotpotQA")
    parser.add_argument("--num-questions", type=int, default=60)
    parser.add_argument("--out-dir", type=Path, default=Path("data/hotpot_bridge"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    bridge_rows = [row for row in ds if row["type"] == "bridge"]

    rng = random.Random(args.seed)
    rng.shuffle(bridge_rows)
    selected = bridge_rows[: args.num_questions]

    docs_by_title: dict[str, dict[str, str]] = {}
    questions_out: list[dict] = []

    for row in selected:
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            if title not in docs_by_title:
                text = " ".join(s.strip() for s in sents if s.strip())
                docs_by_title[title] = {
                    "id": f"hp_{len(docs_by_title):04d}",
                    "title": title,
                    "text": text,
                }

        gold_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        supporting_ids = [docs_by_title[t]["id"] for t in gold_titles if t in docs_by_title]

        questions_out.append(
            {
                "question": row["question"],
                "answers": [row["answer"]],
                "supporting_ids": supporting_ids,
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = args.out_dir / "corpus.jsonl"
    questions_path = args.out_dir / "questions.jsonl"

    corpus_path.write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in docs_by_title.values()) + "\n",
        encoding="utf-8",
    )
    questions_path.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in questions_out) + "\n",
        encoding="utf-8",
    )

    print(f"Corpus salvo em {corpus_path}: {len(docs_by_title)} documentos")
    print(f"Perguntas salvas em {questions_path}: {len(questions_out)} consultas bridge")


if __name__ == "__main__":
    main()