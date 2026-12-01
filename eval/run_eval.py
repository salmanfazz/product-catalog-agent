"""Run the 20-query eval for one search configuration and record the result.

    .venv/bin/python eval/run_eval.py --config raw|untuned|tuned

- raw:     CatalogService.search as shipped (default arguments): the starter kit's keyword
           ranking, the reference 10/20. It makes no decisions, so it has no outcomes.
- untuned: HybridSearch with the SearchConfig values Task 4 shipped, written out here.
- tuned:   untuned plus exactly one change (see docs/eval-notes.md).

The configs are spelled out rather than taken from the SearchConfig defaults, so each run
stays reproducible after the defaults change. Writes eval/results/<config>.json (sorted
keys, rounded scores, no timestamps: re-running gives the same file) and prints top-1,
top-5, the outcome counts and the failing queries.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # running a script in eval/ puts eval/, not the repo root, on sys.path
    sys.path.insert(0, str(ROOT))
# The eval runs offline: load all-MiniLM-L6-v2 from the local Hugging Face cache, never the Hub.
# Set HF_HUB_OFFLINE=0 yourself for the one-time download on a machine without the model.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from agent_app.evaluation import evaluate, summarise  # noqa: E402
from agent_app.search import HybridSearch, SearchConfig, SentenceTransformerEmbedder  # noqa: E402
from agent_app.services import Catalog  # noqa: E402
from catalog import CatalogService  # noqa: E402

QUERIES_PATH = ROOT / "eval" / "queries.json"
RESULTS_DIR = ROOT / "eval" / "results"

UNTUNED = SearchConfig(
    w_sem=0.5, w_kw=0.5, exact_bonus=0.2, both_bonus=0.1, both_threshold=0.3,
    floor=0.55, margin=0.10, min_sem=0.30, top_k=5, exact_code_only=False,
)
# The one change: `exact` only for a whole-code match (docs/eval-notes.md, "The one tuning change").
TUNED = dataclasses.replace(UNTUNED, exact_code_only=True)
CONFIGS = {"untuned": UNTUNED, "tuned": TUNED}


def _round(value: float) -> float:
    return round(float(value), 3)


def run(name: str) -> dict:
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    hits_by_query: dict[str, list[dict]] = {}

    if name == "raw":
        service = CatalogService()

        def rank_fn(query: str) -> list[str]:
            return [row["id"] for row in service.search(query)]

        decide_fn = None
        config_record = "CatalogService.search(query), default arguments"
    else:
        config = CONFIGS[name]
        search = HybridSearch(Catalog(), config=config, embedder=SentenceTransformerEmbedder())

        def rank_fn(query: str) -> list[str]:
            hits = search.rank(query, limit=5)
            hits_by_query[query] = [
                {"id": h.id, "score": _round(h.score), "sem": _round(h.sem), "kw": _round(h.kw), "exact": h.exact}
                for h in hits
            ]
            return [h.id for h in hits]

        def decide_fn(query: str) -> tuple[str, list[str]]:
            decision = search.decide(query)
            return decision.status, [h.id for h in decision.hits]

        config_record = dataclasses.asdict(config)

    rows = evaluate(queries, rank_fn, decide_fn)
    result = summarise(rows)
    per_query = []
    for row in rows:
        entry = {
            "query": row.query,
            "expected_id": row.expected,
            "top1_id": row.top1,
            "top5_ids": row.top5,
            "top1_pass": row.top1_pass,
            "top5_pass": row.top5_pass,
        }
        if decide_fn is not None:
            entry.update(status=row.status, outcome=row.outcome, top5_hits=hits_by_query[row.query])
        per_query.append(entry)
    return {
        "config": name,
        "search_config": config_record,
        "top1": result.top1,
        "top5": result.top5,
        "total": result.total,
        "outcomes": result.outcomes,
        "failures": [dataclasses.asdict(f) for f in result.failures],
        "queries": per_query,
    }


def report(record: dict) -> str:
    total = record["total"]
    lines = [
        f"config: {record['config']}",
        f"top-1: {record['top1']}/{total}",
        f"top-5: {record['top5']}/{total}",
    ]
    if record["outcomes"]:
        lines.append("outcomes: " + ", ".join(f"{k}={v}" for k, v in record["outcomes"].items()))
    else:
        lines.append("outcomes: none (no decisions in this config)")
    lines.append(f"top-1 failures ({len(record['failures'])}):")
    for f in record["failures"]:
        lines.append(f"  {f['query']!r}: expected {f['expected']}, got {f['got']}")
    if record["outcomes"]:
        lines.append("decisions not auto_correct:")
        for q in record["queries"]:
            if q["outcome"] != "auto_correct":
                lines.append(f"  {q['query']!r}: {q['status']} -> {q['outcome']} (top-1 {q['top1_id']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, choices=["raw", *CONFIGS])
    args = parser.parse_args(argv)
    record = run(args.config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.config}.json"
    out.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report(record))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
