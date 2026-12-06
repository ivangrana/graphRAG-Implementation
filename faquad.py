import json
from pathlib import Path


def convert_faquad(faquad_json_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(faquad_json_path.read_text(encoding="utf-8"))

    context_to_id: dict[tuple[str, str], str] = {}
    corpus_records: list[dict] = []
    question_records: list[dict] = []

    for article in raw["data"]:
        title = article.get("title", "").strip()
        for para in article["paragraphs"]:
            context = para["context"].strip()
            key = (title, context)

            if key not in context_to_id:
                doc_id = f"faquad_{len(corpus_records)}"
                context_to_id[key] = doc_id
                corpus_records.append({
                    "id": doc_id,
                    "title": title,
                    "text": context,
                })

            doc_id = context_to_id[key]

            for qa in para["qas"]:
                answers = list({a["text"].strip() for a in qa.get("answers", []) if a.get("text")})
                if not answers:
                    continue
                question_records.append({
                    "question": qa["question"].strip(),
                    "answers": answers,
                    "supporting_ids": [doc_id],
                })

    with (out_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for row in corpus_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out_dir / "questions.jsonl").open("w", encoding="utf-8") as f:
        for row in question_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Gerados {len(corpus_records)} documentos e {len(question_records)} perguntas em {out_dir}")

if __name__ == "__main__":
    convert_faquad(Path("faquad_train.json"), Path("data/faquad"))