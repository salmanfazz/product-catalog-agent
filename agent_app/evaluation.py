"""Scoring for the 20-query eval: ranking quality (top-1 / top-5) and decision quality (outcomes).

Pure functions over plain callables: no I/O, no catalog, no model. `eval/run_eval.py` builds
the rank and decide functions, calls `evaluate` and `summarise`, and writes the results.

"Top-1" always means the best-ranked hit, even when the search tool would ask a
clarification; `outcomes` says what the agent would actually have done with each query:
- auto_correct: selected, and the selected product is the expected one;
- auto_wrong: selected, but a different product;
- clarified_expected_in_top5: needs_clarification, and the expected product is among the choices;
- clarified_expected_missing: needs_clarification, and it is not;
- no_results: the tool would report that nothing matched.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

OUTCOME_KEYS = (
    "auto_correct",
    "auto_wrong",
    "clarified_expected_in_top5",
    "clarified_expected_missing",
    "no_results",
)

RankFn = Callable[[str], list[str]]
DecideFn = Callable[[str], tuple[str, list[str]]]


@dataclass(frozen=True)
class Failure:
    query: str
    expected: str
    got: str | None


@dataclass(frozen=True)
class EvalResult:
    top1: int
    top5: int
    total: int
    failures: list[Failure]  # top-1 misses, in query order
    outcomes: dict[str, int]  # empty when no decide function was given


@dataclass(frozen=True)
class QueryResult:
    query: str
    expected: str
    top1: str | None
    top5: list[str]
    top1_pass: bool
    top5_pass: bool
    status: str | None  # None when no decide function was given
    outcome: str | None


def classify(status: str, choices: list[str], expected: str) -> str:
    """The outcome bucket for one decision (`choices` are the decision's hit ids, best first)."""
    if status == "selected":
        return "auto_correct" if choices and choices[0] == expected else "auto_wrong"
    if status == "needs_clarification":
        return "clarified_expected_in_top5" if expected in choices[:5] else "clarified_expected_missing"
    if status == "no_results":
        return "no_results"
    raise ValueError(f"unknown decision status: {status!r}")


def evaluate(queries: list[dict], rank_fn: RankFn, decide_fn: DecideFn | None = None) -> list[QueryResult]:
    """One row per query, in the order given."""
    rows = []
    for item in queries:
        query, expected = item["query"], item["expected_id"]
        top5 = list(rank_fn(query))[:5]
        top1 = top5[0] if top5 else None
        status = outcome = None
        if decide_fn is not None:
            status, choices = decide_fn(query)
            outcome = classify(status, list(choices), expected)
        rows.append(QueryResult(query, expected, top1, top5, top1 == expected, expected in top5, status, outcome))
    return rows


def summarise(rows: list[QueryResult]) -> EvalResult:
    outcomes: dict[str, int] = {}
    if rows and rows[0].outcome is not None:
        outcomes = dict.fromkeys(OUTCOME_KEYS, 0)
        for row in rows:
            outcomes[row.outcome] += 1
    return EvalResult(
        top1=sum(row.top1_pass for row in rows),
        top5=sum(row.top5_pass for row in rows),
        total=len(rows),
        failures=[Failure(row.query, row.expected, row.top1) for row in rows if not row.top1_pass],
        outcomes=outcomes,
    )


def score(queries: list[dict], rank_fn: RankFn, decide_fn: DecideFn | None = None) -> EvalResult:
    return summarise(evaluate(queries, rank_fn, decide_fn))
