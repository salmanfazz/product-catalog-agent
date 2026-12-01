"""Tests for the eval scoring function, with stub rank and decide functions (no catalog, no model)."""
from __future__ import annotations

import pytest

from agent_app.evaluation import EvalResult, Failure, evaluate, score

QUERIES = [
    {"query": "alpha", "expected_id": "A"},
    {"query": "bravo", "expected_id": "B"},
    {"query": "charlie", "expected_id": "C"},
    {"query": "delta", "expected_id": "D"},
    {"query": "echo", "expected_id": "E"},
]

# alpha: right at rank 1 / bravo: rank 2 / charlie: rank 5 / delta: not ranked at all / echo: no hits.
RANKS = {
    "alpha": ["A", "X", "Y"],
    "bravo": ["X", "B", "Y"],
    "charlie": ["X", "Y", "Z", "W", "C", "V"],
    "delta": ["X", "Y", "Z", "W", "V", "D"],  # D is 6th: outside the top 5
    "echo": [],
}

# One query per outcome bucket.
DECISIONS = {
    "alpha": ("selected", ["A", "X"]),                         # auto_correct
    "bravo": ("selected", ["X", "B"]),                         # auto_wrong
    "charlie": ("needs_clarification", ["X", "Y", "Z", "W", "C"]),  # clarified_expected_in_top5
    "delta": ("needs_clarification", ["X", "Y", "Z", "W", "V"]),    # clarified_expected_missing
    "echo": ("no_results", []),                                # no_results
}


def rank_fn(query: str) -> list[str]:
    return RANKS[query]


def decide_fn(query: str) -> tuple[str, list[str]]:
    return DECISIONS[query]


def test_score_counts_top1_and_top5():
    result = score(QUERIES, rank_fn)
    assert isinstance(result, EvalResult)
    assert (result.top1, result.top5, result.total) == (1, 3, 5)


def test_score_lists_failing_queries_by_name():
    result = score(QUERIES, rank_fn)
    assert result.failures == [
        Failure(query="bravo", expected="B", got="X"),
        Failure(query="charlie", expected="C", got="X"),
        Failure(query="delta", expected="D", got="X"),
        Failure(query="echo", expected="E", got=None),
    ]


def test_outcomes_classify_each_decision():
    result = score(QUERIES, rank_fn, decide_fn)
    assert result.outcomes == {
        "auto_correct": 1,
        "auto_wrong": 1,
        "clarified_expected_in_top5": 1,
        "clarified_expected_missing": 1,
        "no_results": 1,
    }
    assert sum(result.outcomes.values()) == result.total


def test_outcomes_empty_without_decide_fn():
    assert score(QUERIES, rank_fn).outcomes == {}


def test_outcome_keys_present_even_when_zero():
    only_alpha = [QUERIES[0]]
    assert score(only_alpha, rank_fn, decide_fn).outcomes == {
        "auto_correct": 1,
        "auto_wrong": 0,
        "clarified_expected_in_top5": 0,
        "clarified_expected_missing": 0,
        "no_results": 0,
    }


def test_unknown_decision_status_is_an_error():
    with pytest.raises(ValueError, match="maybe"):
        score(QUERIES[:1], rank_fn, lambda query: ("maybe", ["A"]))


def test_evaluate_gives_one_row_per_query_in_order():
    rows = evaluate(QUERIES, rank_fn, decide_fn)
    assert [row.query for row in rows] == ["alpha", "bravo", "charlie", "delta", "echo"]
    charlie = rows[2]
    assert charlie.expected == "C"
    assert charlie.top1 == "X"
    assert charlie.top5 == ["X", "Y", "Z", "W", "C"]  # truncated to five
    assert (charlie.top1_pass, charlie.top5_pass) == (False, True)
    assert (charlie.status, charlie.outcome) == ("needs_clarification", "clarified_expected_in_top5")
    assert (rows[4].top1, rows[4].top5, rows[4].outcome) == (None, [], "no_results")


def test_evaluate_without_decide_fn_has_no_status():
    rows = evaluate(QUERIES[:1], rank_fn)
    assert (rows[0].status, rows[0].outcome) == (None, None)
