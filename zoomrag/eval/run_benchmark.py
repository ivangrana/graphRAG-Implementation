"""Benchmark de recuperação/resposta sobre 2Wiki/HotpotQA/MuSiQue (§12).

Formatos de entrada esperados (JSONL):
  corpus:    {"id": str, "title": str, "text": str}
  questions: {"question": str, "answers": [str, ...], "supporting_ids": [str, ...]}

Exemplo:
  uv run python -m zoomrag.eval.run_benchmark \
      --corpus corpus.jsonl --questions questions.jsonl \
      --index-dir index/ --limit 1000 --batch-size 64
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..config import ZoomRAGConfig
from ..embed import OpenRouterEmbedder
from ..index import Document
from ..llm import OpenRouterLLM
from ..pipeline import ZoomRAG
from .metrics import best_over_answers, evidence_recall, rtpq_summary


def load_corpus(path: Path) -> list[Document]:
    docs = []
    for line in path.read_text().splitlines():
        if line:
            d = json.loads(line)
            docs.append(Document(id=d["id"], title=d.get("title", ""), text=d["text"]))
    return docs


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark ZoomRAG (§12)")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--answers", action="store_true", help="também gerar respostas (EM/F1)")
    parser.add_argument("--config", type=Path, default=None, help="config.json com overrides")
    args = parser.parse_args(argv)

    cfg = ZoomRAGConfig()
    if args.config:
        cfg = ZoomRAGConfig.from_dict(json.loads(args.config.read_text()))
    cfg.batch_size = args.batch_size

    llm = OpenRouterLLM(timeout=cfg.llm_timeout_s)
    embedder = OpenRouterEmbedder(
        cfg.embed_model, batch_size=cfg.embed_batch_size, cache_dir=args.index_dir / "emb_cache"
    )

    if (args.index_dir / "config.json").exists():
        rag = ZoomRAG.load(args.index_dir, llm, embedder, cfg)
    else:
        corpus = load_corpus(args.corpus)
        print(f"Indexando {len(corpus)} documentos em {args.index_dir} ...")
        rag = ZoomRAG.build(corpus, cfg, llm, embedder, out_dir=args.index_dir)

    questions = load_questions(args.questions)[: args.limit]
    timings: list[float] = []
    em_sum = f1_sum = rec_sum = 0.0
    answered = 0

    for start in range(0, len(questions), args.batch_size):
        batch = questions[start : start + args.batch_size]
        qs = [q["question"] for q in batch]
        t0 = time.perf_counter()
        results = rag.retrieve_batch(qs)
        batch_s = time.perf_counter() - t0
        timings.extend([batch_s / len(batch)] * len(batch))

        for q, r in zip(batch, results):
            retrieved = [rag.index.docs[d_idx].id for d_idx, _ in r.docs]
            rec_sum += evidence_recall(retrieved, q.get("supporting_ids", []))
            if args.answers:
                ans = rag.answer_batch([q["question"]])[0]
                em, f1 = best_over_answers(ans.answer, q["answers"])
                em_sum += em
                f1_sum += f1
                answered += 1

    n = max(len(questions), 1)
    print(f"Consultas: {len(questions)}")
    print(f"Evidence recall: {rec_sum / n:.4f}")
    if answered:
        print(f"EM: {em_sum / answered:.4f}  F1: {f1_sum / answered:.4f}")
    rtpq = rtpq_summary(timings)
    print(f"RTPQ: mean={rtpq['mean']:.4f}s  p95={rtpq['p95']:.4f}s  p99={rtpq['p99']:.4f}s")


if __name__ == "__main__":
    main()
