"""Retrieval evaluation: hit-rate@k and Mean Reciprocal Rank.

Reads a JSON file of labelled queries:

    [
      {"question": "What is chunk overlap for?", "expected_source": "rag_notes.txt"},
      ...
    ]

A retrieval is a "hit" if any of the top-k chunks comes from the expected
source document. Run:

    python -m src.evaluate --docs sample_docs --queries eval_queries.json --k 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .embed_store import VectorStore
from .ingest import load_corpus


def evaluate(docs_folder: str, queries_path: str, k: int = 4) -> dict:
    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))

    store = VectorStore()
    store.build(load_corpus(docs_folder))

    hits, reciprocal_ranks = 0, []
    for item in queries:
        results = store.search(item["question"], k=k)
        rank = next(
            (i for i, r in enumerate(results, 1)
             if r.chunk.source == item["expected_source"]),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    n = len(queries)
    metrics = {
        "queries": n,
        f"hit_rate@{k}": round(hits / n, 3) if n else 0.0,
        "mrr": round(sum(reciprocal_ranks) / n, 3) if n else 0.0,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default="sample_docs")
    parser.add_argument("--queries", default="eval_queries.json")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    metrics = evaluate(args.docs, args.queries, args.k)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
