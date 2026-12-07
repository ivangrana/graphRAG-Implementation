import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .embed import OpenRouterEmbedder
from .eval.metrics import best_over_answers, evidence_recall, rtpq_summary
from .generate import build_context, generate_answer
from .index import load_index
from .llm import OpenRouterLLM


def run_naive_rag(
    index_dir: Path,
    questions_path: Path,
    limit: int | None = None,
    with_answers: bool = True,
) -> None:
    index = load_index(index_dir)
    cfg = index.cfg

    rows = [
        json.loads(line)
        for line in questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]

    queries = [r["question"] for r in rows]
    embedder = OpenRouterEmbedder(
        cfg.embed_model,
        batch_size=cfg.embed_batch_size,
        cache_dir=Path(".cache/embeddings"),
    )
    llm = OpenRouterLLM(timeout=cfg.llm_timeout_s)

    # 1. Recuperação densa pura (embedding da consulta + cosseno com doc_emb)
    t0 = time.perf_counter()
    q_emb = embedder.embed([cfg.query_prefix + q for q in queries])
    t_embed = time.perf_counter() - t0

    t0 = time.perf_counter()
    sims = q_emb @ index.doc_emb.T  # vetores já estão L2-normalizados
    k = min(cfg.top_k_docs, index.n_docs)
    part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(sims, part, axis=1)
    order = np.argsort(-part_scores, axis=1)
    top_indices = np.take_along_axis(part, order, axis=1)
    t_search = time.perf_counter() - t0

    per_query_time = (t_embed + t_search) / max(len(queries), 1)
    timings = [per_query_time] * len(queries)

    recalls = []
    for row, doc_idxs in zip(rows, top_indices):
        retrieved_ids = [index.docs[i].id for i in doc_idxs]
        recalls.append(evidence_recall(retrieved_ids, row["supporting_ids"]))

    print(f"Baseline: NaiveRAG (Top-{k}) | Consultas: {len(queries)}")
    print(f"Evidence recall: {np.mean(recalls):.4f}")

    # 2. Geração com o mesmo prompt CoT do ZoomRAG
    if with_answers:
        def answer_one(item: tuple[str, np.ndarray]) -> str:
            q, doc_idxs = item
            texts = [index.docs[i].text for i in doc_idxs]
            titles = [index.docs[i].title for i in doc_idxs]
            context = build_context(texts, titles)
            return generate_answer(llm, q, context, cfg.answer_model)

        with ThreadPoolExecutor(max_workers=cfg.llm_max_concurrency) as pool:
            preds = list(pool.map(answer_one, zip(queries, top_indices)))

        ems, f1s = [], []
        for pred, row in zip(preds, rows):
            em, f1 = best_over_answers(pred, row["answers"])
            ems.append(em)
            f1s.append(f1)
        print(f"EM: {np.mean(ems):.4f}  F1: {np.mean(f1s):.4f}")

    rtpq = rtpq_summary(timings)
    print(f"RTPQ: mean={rtpq['mean']:.4f}s  p95={rtpq['p95']:.4f}s  p99={rtpq['p99']:.4f}s")


if __name__ == "__main__":
    run_naive_rag(
        index_dir=Path("index_faquad_teste"),
        questions_path=Path("data/faquad/questions.jsonl"),
        limit=10,          # remova ou ajuste para rodar o conjunto inteiro
        with_answers=True,
    )