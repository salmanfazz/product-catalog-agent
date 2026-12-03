"""Tests for hybrid search (keyword + embeddings) and the select / clarify / no-results decision.

Fast tests use `FakeEmbedder` and never load the real model. Every test of `decide` passes an
explicit `SearchConfig`, so changing the defaults cannot break them. The exceptions are
deliberate: `test_shipped_defaults_are_the_tuned_config` and the slow real-model tests
(`real_search`) check the shipped `SearchConfig()` defaults.
"""
from __future__ import annotations

import dataclasses
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from agent_app.search import (
    HybridSearch,
    SearchConfig,
    SentenceTransformerEmbedder,
    is_exact,
    keyword_score,
    merge_score,
    normalise,
    tokenise,
)
from agent_app.services import Catalog
from catalog import CatalogService
from tests.conftest import FakeEmbedder

# Written out in full on purpose: these must not follow the defaults.
CONFIG = SearchConfig(
    w_sem=0.5, w_kw=0.5, exact_bonus=0.2, both_bonus=0.1, both_threshold=0.3,
    floor=0.55, margin=0.10, min_sem=0.25, top_k=5, exact_code_only=False,
)


class ConstantEmbedder:
    """Every text gets the same unit vector, so semantic similarity is 1.0 for every product."""

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        out[:, 0] = 1.0
        return out


def _fake_search(config: SearchConfig = CONFIG, embedder=None) -> HybridSearch:
    return HybridSearch(Catalog(), config=config, embedder=embedder or FakeEmbedder())


# ---------------------------------------------------------------- pure scoring functions


def test_normalise_folds_case_space_and_unicode_dashes():
    assert normalise("  MCB–63A–C ") == "mcb-63a-c"  # en dashes (P-0024's code)
    assert normalise("a—b‑c") == "a-b-c"  # em dash, non-breaking hyphen
    assert normalise("CBL-PVC-25 ") == "cbl-pvc-25"  # trailing space (P-0011's code)
    assert normalise("Hex   Bolt\tM12") == "hex bolt m12"


def test_tokenise_splits_on_non_alphanumerics():
    assert tokenise("FST-HB-M12X50") == ["fst", "hb", "m12x50"]
    assert tokenise("hex bolt m12 50") == ["hex", "bolt", "m12", "50"]
    assert tokenise("!!! --- ") == []


def test_keyword_score_is_fraction_of_tokens_found():
    haystack = normalise("Hex Bolt M12 x 50mm FST-HB-M12X50")
    assert keyword_score(["hex", "bolt"], haystack) == 1.0
    assert keyword_score(["hex", "nut"], haystack) == 0.5
    assert keyword_score(["m12x50"], haystack) == 1.0  # inside the code
    assert keyword_score([], haystack) == 0.0


def test_keyword_score_counts_a_plural_by_its_singular():
    haystack = normalise("Measuring Tape 5m HT-TAPE-5M")
    assert keyword_score(["measuring", "tapes"], haystack) == 1.0
    assert keyword_score(["measuring", "drills"], haystack) == 0.5
    assert keyword_score(["ings"], haystack) == 1.0  # four letters: trimmed to "ing"
    assert keyword_score(["hts"], haystack) == 0.0  # three letters or fewer are never trimmed


def test_is_exact_on_code_or_name_code_substring():
    code, name_code = normalise("MCB–63A–C"), normalise("MCB 63A Curve C MCB–63A–C")
    assert is_exact(normalise("mcb-63a-c"), code, name_code)  # ASCII hyphen matches en dash
    assert is_exact(normalise("63a curve"), code, name_code)
    assert not is_exact(normalise("mcb 63 amp"), code, name_code)
    assert not is_exact("", code, name_code)


def test_merge_score_bounds():
    assert merge_score(1.0, 1.0, True, CONFIG) == pytest.approx(1.0)
    assert merge_score(0.0, 0.0, False, CONFIG) == 0.0
    # 0.5*0.4 + 0.5*0.5 + 0 + 0.1 (both above 0.3), over 1.3
    assert merge_score(0.4, 0.5, False, CONFIG) == pytest.approx(0.55 / 1.3)


# ---------------------------------------------------------------- rank


def test_exact_code_ranks_first(search):
    # Default config (exact_code_only=True): only P-0001's code equals the query, so it alone is
    # exact. P-0002 (code FST-HB-M12X50-HD) is still kw 1. With exact_code_only=False both are
    # exact; see test_exact_code_only_needs_the_whole_code.
    hits = search.rank("FST-HB-M12X50")
    assert hits[0].id == "P-0001"
    assert hits[0].exact is True
    assert hits[0].kw == 1.0


@pytest.mark.parametrize(
    ("exact_code_only", "expected_exact"),
    [
        # Substring rule: the query is inside P-0002's code too, and inside P-0042's *name*.
        (False, {"FST-HB-M12X50": {"P-0001", "P-0002"}, "TORQMAX": {"P-0042", "P-0043"}}),
        # Whole-code rule: only the product whose code is the query (P-0043's code is TORQMAX).
        (True, {"FST-HB-M12X50": {"P-0001"}, "TORQMAX": {"P-0043"}}),
    ],
)
def test_exact_code_only_needs_the_whole_code(exact_code_only, expected_exact):
    search = _fake_search(dataclasses.replace(CONFIG, exact_code_only=exact_code_only))
    for query, ids in expected_exact.items():
        assert {hit.id for hit in search.rank(query, limit=63) if hit.exact} == ids, query


def test_category_filter_applies(search):
    hits = search.rank("cable", category="Plumbing", limit=63)
    plumbing = {row["id"] for row in Catalog().in_category("Plumbing")}
    assert hits and {hit.id for hit in hits} <= plumbing

    hits = search.rank("cable", category="  cables & wiring ", limit=63)
    assert len(hits) == 13
    assert all(Catalog().get(hit.id)["category"] == "Cables & Wiring" for hit in hits)

    assert search.rank("cable", category="Electricalz") == []


def test_scores_between_0_and_1(search):
    for query in ["FST-HB-M12X50", "cable", "hex bolt m12 50", "safety", "x", "pizza"]:
        for hit in search.rank(query, limit=63):
            assert 0.0 <= hit.score <= 1.0
            assert 0.0 <= hit.sem <= 1.0
            assert 0.0 <= hit.kw <= 1.0
            assert type(hit.score) is float and type(hit.exact) is bool
    # the largest score the formula allows is exactly 1 (everything maxed out)
    top = HybridSearch(Catalog(), config=CONFIG, embedder=ConstantEmbedder()).rank("Safety Helmet Vented")
    assert top[0].id == "P-0049"
    assert top[0].score == pytest.approx(1.0)


def test_rank_is_deterministic_and_ties_break_by_id():
    search = _fake_search(embedder=ConstantEmbedder())
    hits = search.rank("cable gland pg16", limit=2)
    assert [hit.id for hit in hits] == ["P-0017", "P-0018"]
    assert hits[0].score == hits[1].score
    assert search.rank("cable gland pg16", limit=2) == hits


class SlowBuildEmbedder(FakeEmbedder):
    """Makes the 63-row build slow so concurrent first queries really overlap."""

    def encode(self, texts: list[str]) -> np.ndarray:
        if len(texts) > 1:
            time.sleep(0.05)
        return super().encode(texts)


def test_product_embeddings_built_once_and_thread_safe():
    embedder = SlowBuildEmbedder()
    search = HybridSearch(Catalog(), config=CONFIG, embedder=embedder)
    assert embedder.calls == []  # nothing embedded at construction
    threads = [threading.Thread(target=search.rank, args=("hex bolt",)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    search.rank("cable", category="Plumbing")
    assert embedder.calls.count(63) == 1
    assert sorted(embedder.calls) == [1] * 9 + [63]


# ---------------------------------------------------------------- decide


def test_unique_confident_match_is_selected():
    # The fake embedder only sees words, so use a name (a bare code gets sem 0 from it).
    decision = _fake_search().decide("Safety Helmet Vented")
    assert decision.status == "selected"
    assert [hit.id for hit in decision.hits[:2]] == ["P-0049", "P-0048"]  # vented, then plain
    assert decision.hits[0].exact is True
    assert decision.hits[0].score >= CONFIG.floor
    assert decision.hits[0].score - decision.hits[1].score >= CONFIG.margin


def test_near_tie_needs_clarification():
    # P-0017 and P-0018 share the name "Cable Gland PG16"; with identical embeddings they tie.
    decision = _fake_search(embedder=ConstantEmbedder()).decide("Cable Gland PG16")
    assert decision.status == "needs_clarification"
    assert [hit.id for hit in decision.hits[:2]] == ["P-0017", "P-0018"]
    assert decision.hits[0].score >= CONFIG.floor
    assert decision.hits[0].score - decision.hits[1].score < CONFIG.margin


def test_single_candidate_counts_its_score_as_margin(tmp_path):
    # Every real category has 4+ rows, so use a one-row catalog to reach the single-hit rule.
    row = Catalog().get("P-0035")
    path = tmp_path / "one.json"
    path.write_text(json.dumps([row]))
    search = HybridSearch(Catalog(CatalogService(path)), config=CONFIG, embedder=FakeEmbedder())
    decision = search.decide("Wireless Door Bell")
    assert decision.status == "selected"
    assert [hit.id for hit in decision.hits] == ["P-0035"]


def test_top_k_of_one_still_compares_against_runner_up():
    # top_k only caps the hits returned; the margin check still sees the second-best product.
    config = SearchConfig(
        w_sem=0.5, w_kw=0.5, exact_bonus=0.2, both_bonus=0.1, both_threshold=0.3,
        floor=0.55, margin=0.10, min_sem=0.25, top_k=1, exact_code_only=True,
    )
    decision = _fake_search(config, embedder=ConstantEmbedder()).decide("Cable Gland PG16")
    assert decision.status == "needs_clarification"
    assert [hit.id for hit in decision.hits] == ["P-0017"]


@pytest.mark.parametrize(
    "query",
    ["", "   ", "!!!", "#" * 5000],
    ids=["empty", "spaces", "punctuation", "5000-punctuation"],
)
def test_garbage_query_is_no_results(query):
    # ConstantEmbedder gives every product sem 1.0, so the min_sem branch cannot produce
    # no_results here: only the "no letters or digits" guard can.
    search = _fake_search(embedder=ConstantEmbedder())
    decision = search.decide(query)
    assert decision.status == "no_results"
    assert decision.hits == []
    assert search.rank(query) == []


def test_long_nonsense_query_is_no_results():
    # One 5,000-char token that matches nothing: kw 0 and (fake) sem 0, so min_sem decides.
    decision = _fake_search().decide("qzxv" * 1250)
    assert decision.status == "no_results"
    assert decision.hits == []


def test_unknown_category_is_no_results():
    decision = _fake_search().decide("hex bolt", category="Electricalz")
    assert decision.status == "no_results"
    assert decision.hits == []


def test_decision_hits_capped_at_top_k():
    config = SearchConfig(
        w_sem=0.5, w_kw=0.5, exact_bonus=0.2, both_bonus=0.1, both_threshold=0.3,
        floor=0.55, margin=0.10, min_sem=0.25, top_k=3, exact_code_only=True,
    )
    decision = _fake_search(config).decide("cable")
    assert decision.status == "needs_clarification"
    assert len(decision.hits) == 3
    assert len(_fake_search().decide("cable").hits) == 5


@pytest.mark.parametrize(("query", "expected"), [
    ("pvc cable", ["P-0010", "P-0011", "P-0012"]),  # not the gland or trunking that only say "cable"
    ("pvc cables", ["P-0010", "P-0011", "P-0012"]),  # a plural is the same words
    ("torqmax", ["P-0042", "P-0043"]),  # not padded to five with products that match nothing
])
def test_clarification_offers_only_the_products_that_match_every_word(query, expected):
    decision = _fake_search(embedder=ConstantEmbedder()).decide(query)
    assert decision.status == "needs_clarification"
    assert sorted(hit.id for hit in decision.hits) == expected


def test_clarification_with_one_full_match_keeps_the_hits_within_the_margin():
    # a runner-up close enough to block the auto-select is a real alternative, so it stays a choice
    config = dataclasses.replace(CONFIG, margin=0.40)  # the full match scores 1.0 here, half matches 0.65
    decision = _fake_search(config, embedder=ConstantEmbedder()).decide("armoured 4.0mm")
    assert decision.status == "needs_clarification"
    assert decision.hits[0].id == "P-0013" and len(decision.hits) > 1


def test_shipped_defaults_are_the_tuned_config():
    # docs/eval-notes.md, "Shipped config": the untuned values plus exact_code_only=True.
    assert SearchConfig() == SearchConfig(
        w_sem=0.5, w_kw=0.5, exact_bonus=0.2, both_bonus=0.1, both_threshold=0.3,
        floor=0.55, margin=0.10, min_sem=0.30, top_k=5, exact_code_only=True,
    )


# ---------------------------------------------------------------- slow: real model

EVAL = json.loads((Path(__file__).parent.parent / "eval" / "queries.json").read_text())
OFF_CATALOG = ["pizza", "iphone charger", "banana bread recipe"]
# No min_sem separates all three off-catalog queries from all 20 eval queries:
# "dynabolt" (no keyword match; best sem 0.247, and its best hit P-0017 is the wrong product)
# scores below "iphone charger" (0.261). min_sem=0.30 keeps the off-catalog queries out and
# turns "dynabolt" into no_results too. See docs/eval-notes.md, "min_sem calibration".
# The shipped tuning change (exact_code_only) does not move this for these queries: it only
# lowers hits with kw 1, and the min_sem rule only applies when the best hit has kw 0.
KNOWN_COLLISIONS = {"dynabolt"}


@pytest.fixture(scope="module")
def real_search() -> HybridSearch:
    """The shipped configuration (SearchConfig defaults) with the real model."""
    return HybridSearch(Catalog(), config=SearchConfig(), embedder=SentenceTransformerEmbedder())


@pytest.mark.slow
def test_real_model_loads_and_ranks(real_search):
    hits = real_search.rank("fluorescent worker jacket")
    assert "P-0052" in [hit.id for hit in hits]


@pytest.mark.slow
@pytest.mark.parametrize("query", ["measuring tape", "measuring tapes"])
def test_a_plural_name_is_selected_like_the_singular(real_search, query):
    # The plural used to score 0.514, under the floor, and came back as a one-choice clarification.
    decision = real_search.decide(query)
    assert (decision.status, decision.hits[0].id) == ("selected", "P-0041")


@pytest.mark.slow
def test_out_of_catalog_queries_are_no_results(real_search):
    for query in OFF_CATALOG + [item["query"] for item in EVAL]:
        best = real_search.rank(query, limit=1)[0]
        print(f"{query!r:40} best={best.id} sem={best.sem:.3f} kw={best.kw:.2f}")
    for query in OFF_CATALOG:
        assert real_search.decide(query).status == "no_results", query
    for item in EVAL:
        status = real_search.decide(item["query"]).status
        if item["query"] in KNOWN_COLLISIONS:
            assert status == "no_results", item["query"]
        else:
            assert status != "no_results", item["query"]


# Known failures outside the 20 eval queries, pinned with the shipped defaults so they stay on
# record (docs/eval-notes.md, "Known search failures outside the eval set"). These assert what the
# search does today, not what it should do: a change that fixes one must update this test and the
# notes together.


@pytest.mark.slow
def test_known_wrong_auto_select_torq_max(real_search):
    # Known wrong selection, not desired behaviour: "torq max" auto-selects the empty brand stub
    # P-0042 (name "TORQMAX") instead of the torque wrench P-0043 (code "TORQMAX"). Both get full
    # keyword credit through substrings, neither gets the exact-code bonus, and the stub's
    # semantic score wins.
    wrong = real_search.decide("torq max")
    assert wrong.status == "selected"
    assert [hit.id for hit in wrong.hits[:2]] == ["P-0042", "P-0043"]
    # Measured here: 0.649 against 0.424, lead 0.225, far over the 0.10 margin.
    # With a word only the wrench has, the right product ranks first. (Measured here it is also
    # selected, 0.642 against 0.503, lead 0.139; the status is not pinned, being only 0.039 over
    # the margin, which another torch build could move.)
    right = real_search.decide("torqmax wrench")
    assert right.hits and right.hits[0].id == "P-0043"


@pytest.mark.slow
def test_known_miss_code_typed_without_dashes(real_search):
    # Known miss, not desired behaviour: there is no tolerance for typos or missing separators,
    # so P-0001's code typed without its dashes matches no keyword and finds nothing.
    # Measured here: kw 0 for every product and best sem 0.283 (P-0001), under min_sem 0.30. If
    # this fails with needs_clarification, the embedding moved that sem over 0.30.
    assert real_search.decide("FSTHBM12X50").status == "no_results"
    for query in ("FST-HB-M12X50", "fst-hb-m12x50"):
        decision = real_search.decide(query)
        assert (decision.status, decision.hits[0].id) == ("selected", "P-0001"), query


@pytest.mark.slow
def test_single_typos_in_ordinary_words_still_rank_the_product_first(real_search):
    # Only the ranking is pinned. Measured here, the first two were selected just over the 0.55
    # floor (0.579 and 0.565) and the third was asked (0.514): statuses another build could flip.
    expected = {"tape mesure 5m": "P-0041", "led panle 18w": "P-0032", "angle grindr": "P-0045"}
    for query, product_id in expected.items():
        decision = real_search.decide(query)
        assert decision.hits and decision.hits[0].id == product_id, query
