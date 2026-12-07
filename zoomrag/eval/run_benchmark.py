"""Benchmark de recuperação/resposta e comparação ZoomRAG vs. NaiveRAG (§12).

Formatos de entrada esperados (JSONL):
  corpus:    {"id": str, "title": str, "text": str}
  questions: {"question": str, "answers": [str, ...], "supporting_ids": [str, ...]}

Exemplos:
  uv run python -m zoomrag.eval.run_benchmark \
      --corpus data/faquad/corpus.jsonl --questions data/faquad/questions.jsonl \
      --index-dir index_faquad_teste/ --batch-size 64 --answers --compare
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..config import ZoomRAGConfig
from ..embed import OpenRouterEmbedder
from ..generate import build_context, generate_answer
from ..index import Document
from ..llm import OpenRouterLLM
from ..pipeline import ZoomRAG
from .metrics import best_over_answers, evidence_recall, rtpq_summary


def load_corpus(path: Path) -> list[Document]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            d = json.loads(line)
            docs.append(Document(id=d["id"], title=d.get("title", ""), text=d["text"]))
    return docs


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _eval_zoomrag(
    rag: ZoomRAG,
    llm: OpenRouterLLM,
    questions: list[dict],
    batch_size: int,
    with_answers: bool,
) -> dict[str, float]:
    timings: list[float] = []
    em_sum = f1_sum = rec_sum = 0.0
    answered = 0

    for start in range(0, len(questions), batch_size):
        batch = questions[start : start + batch_size]
        qs = [q["question"] for q in batch]

        t0 = time.perf_counter()
        results = rag.retrieve_batch(qs)
        batch_s = time.perf_counter() - t0
        timings.extend([batch_s / len(batch)] * len(batch))

        for q, r in zip(batch, results):
            retrieved = [rag.index.docs[d_idx].id for d_idx, _ in r.docs]
            rec_sum += evidence_recall(retrieved, q.get("supporting_ids", []))

        if with_answers:
            def gen_one(item: tuple[dict, object]) -> str:
                q_row, res = item
                texts = [rag.index.chunks[c_idx]["text"] for c_idx, _ in res.chunks]  # type: ignore[attr-defined]
                titles = [
                    rag.index.docs[rag.index.chunks[c_idx]["doc_idx"]].title  # type: ignore[attr-defined]
                    for c_idx, _ in res.chunks  # type: ignore[attr-defined]
                ]
                context = build_context(texts, titles)
                return generate_answer(llm, q_row["question"], context, rag.cfg.answer_model)

            with ThreadPoolExecutor(max_workers=rag.cfg.llm_max_concurrency) as pool:
                preds = list(pool.map(gen_one, zip(batch, results)))

            for pred, q_row in zip(preds, batch):
                em, f1 = best_over_answers(pred, q_row["answers"])
                em_sum += em
                f1_sum += f1
                answered += 1

    n = max(len(questions), 1)
    rtpq = rtpq_summary(timings)
    return {
        "queries": float(len(questions)),
        "evidence_recall": rec_sum / n,
        "em": (em_sum / answered) if answered else 0.0,
        "f1": (f1_sum / answered) if answered else 0.0,
        "rtpq_mean": rtpq["mean"],
        "rtpq_p95": rtpq["p95"],
        "rtpq_p99": rtpq["p99"],
    }


def _eval_naive_rag(
    rag: ZoomRAG,
    embedder: OpenRouterEmbedder,
    llm: OpenRouterLLM,
    questions: list[dict],
    batch_size: int,
    with_answers: bool,
) -> dict[str, float]:
    """Baseline NaiveRAG (Top-K por similaridade de cosseno sobre doc_emb)."""
    cfg = rag.cfg
    doc_emb = rag.index.doc_emb
    k = min(cfg.top_k_docs, rag.index.n_docs)

    timings: list[float] = []
    em_sum = f1_sum = rec_sum = 0.0
    answered = 0

    for start in range(0, len(questions), batch_size):
        batch = questions[start : start + batch_size]
        qs = [q["question"] for q in batch]

        t0 = time.perf_counter()
        q_emb = embedder.embed([cfg.query_prefix + q for q in qs])
        sims = q_emb @ doc_emb.T
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-part_scores, axis=1)
        top_indices = np.take_along_axis(part, order, axis=1)
        batch_s = time.perf_counter() - t0
        timings.extend([batch_s / len(batch)] * len(batch))

        for q_row, doc_idxs in zip(batch, top_indices):
            retrieved = [rag.index.docs[int(i)].id for i in doc_idxs]
            rec_sum += evidence_recall(retrieved, q_row.get("supporting_ids", []))

        if with_answers:
            def gen_one(item: tuple[dict, np.ndarray]) -> str:
                q_row, doc_idxs = item
                texts = [rag.index.docs[int(i)].text for i in doc_idxs]
                titles = [rag.index.docs[int(i)].title for i in doc_idxs]
                context = build_context(texts, titles)
                return generate_answer(llm, q_row["question"], context, cfg.answer_model)

            with ThreadPoolExecutor(max_workers=cfg.llm_max_concurrency) as pool:
                preds = list(pool.map(gen_one, zip(batch, top_indices)))

            for pred, q_row in zip(preds, batch):
                em, f1 = best_over_answers(pred, q_row["answers"])
                em_sum += em
                f1_sum += f1
                answered += 1

    n = max(len(questions), 1)
    rtpq = rtpq_summary(timings)
    return {
        "queries": float(len(questions)),
        "evidence_recall": rec_sum / n,
        "em": (em_sum / answered) if answered else 0.0,
        "f1": (f1_sum / answered) if answered else 0.0,
        "rtpq_mean": rtpq["mean"],
        "rtpq_p95": rtpq["p95"],
        "rtpq_p99": rtpq["p99"],
    }


def _print_single(name: str, res: dict[str, float], with_answers: bool) -> None:
    print(f"=== {name} ===")
    print(f"Consultas: {int(res['queries'])}")
    print(f"Evidence recall: {res['evidence_recall']:.4f}")
    if with_answers:
        print(f"EM: {res['em']:.4f}  F1: {res['f1']:.4f}")
    print(
        f"RTPQ: mean={res['rtpq_mean']:.4f}s  "
        f"p95={res['rtpq_p95']:.4f}s  p99={res['rtpq_p99']:.4f}s"
    )


def _print_comparison(
    zoom_res: dict[str, float],
    naive_res: dict[str, float],
    top_k: int,
    with_answers: bool,
) -> None:
    print(f"\nComparação ({int(zoom_res['queries'])} consultas):")
    header = f"{'Métrica':<20} | {'ZoomRAG':>10} | {f'NaiveRAG (Top-{top_k})':>18} | {'Diferença':>10}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    rows = [("Evidence Recall", "evidence_recall", False)]
    if with_answers:
        rows.extend([("Exact Match (EM)", "em", False), ("Token F1", "f1", False)])
    rows.extend(
        [
            ("RTPQ Mean (s)", "rtpq_mean", True),
            ("RTPQ P95 (s)", "rtpq_p95", True),
            ("RTPQ P99 (s)", "rtpq_p99", True),
        ]
    )

    for label, key, is_time in rows:
        z_val = zoom_res[key]
        n_val = naive_res[key]
        diff = z_val - n_val
        fmt = "{:+.4f}s" if is_time else "{:+.4f}"
        z_str = f"{z_val:.4f}s" if is_time else f"{z_val:.4f}"
        n_str = f"{n_val:.4f}s" if is_time else f"{n_val:.4f}"
        print(f"{label:<20} | {z_str:>10} | {n_str:>18} | {fmt.format(diff):>10}")
    print("-" * len(header))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark ZoomRAG (§12)")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--answers", action="store_true", help="também gerar respostas (EM/F1)")
    parser.add_argument("--compare", action="store_true", help="comparar ZoomRAG vs. NaiveRAG")
    parser.add_argument("--out-json", type=Path, default=None, help="salvar métricas em JSON")
    parser.add_argument("--config", type=Path, default=None, help="config.json com overrides")
    args = parser.parse_args(argv)

    cfg = ZoomRAGConfig()
    if args.config:
        cfg = ZoomRAGConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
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
    zoom_res = _eval_zoomrag(rag, llm, questions, args.batch_size, args.answers)

    if args.compare:
        naive_res = _eval_naive_rag(rag, embedder, llm, questions, args.batch_size, args.answers)
        _print_comparison(zoom_res, naive_res, rag.cfg.top_k_docs, args.answers)
        payload = {"zoomrag": zoom_res, "naive_rag": naive_res}
    else:
        _print_single("ZoomRAG", zoom_res, args.answers)
        payload = {"zoomrag": zoom_res}

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()