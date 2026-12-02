"""Tests for the safe catalog wrapper and the 2,000-character result fitting."""
import copy
import json

import pytest

from agent_app.services import MAX_TOOL_CHARS, Catalog, choice_row, compact_row, fit
from catalog import ProductNotFound


@pytest.fixture
def catalog() -> Catalog:
    return Catalog()


def _size(value) -> int:
    return len(json.dumps(value))


# ---------------------------------------------------------------- Catalog


def test_max_tool_chars_is_2000():
    assert MAX_TOOL_CHARS == 2000


def test_get_returns_copy(catalog):
    row = catalog.get("P-0001")
    original_name = row["name"]
    row["name"] = "MUTATED"
    row["extra"] = 1
    assert catalog.get("P-0001")["name"] == original_name
    assert "extra" not in catalog.get("P-0001")


def test_all_returns_copies(catalog):
    rows = catalog.all()
    assert len(rows) == 63
    rows[0]["name"] = "MUTATED"
    rows.pop()
    assert catalog.all()[0]["name"] != "MUTATED"
    assert len(catalog.all()) == 63


def test_get_unknown_raises(catalog):
    with pytest.raises(ProductNotFound):
        catalog.get("P-9999")


def test_null_price_and_stock_pass_through_as_none(catalog):
    assert catalog.get("P-0053")["price"] is None
    assert catalog.get("0090012")["price"] is None
    assert catalog.get("P-0008")["stock"] is None


def test_categories_keep_electrical_and_electricals_separate(catalog):
    cats = catalog.categories()
    assert len(cats) == 10
    assert "Electrical" in cats and "Electricals" in cats


def test_in_category_actually_filters(catalog):
    rows = catalog.in_category("Fasteners")
    assert len(rows) == 9
    assert all(r["category"] == "Fasteners" for r in rows)
    assert len(rows) != len(catalog.all())


def test_in_category_ignores_case_and_surrounding_space(catalog):
    assert catalog.in_category("  fasteners ") == catalog.in_category("Fasteners")


def test_in_category_does_not_merge_electrical_and_electricals(catalog):
    assert len(catalog.in_category("Electrical")) == 5
    assert len(catalog.in_category("Electricals")) == 4
    assert catalog.in_category("Electric") == []


def test_in_category_unknown_is_empty(catalog):
    assert catalog.in_category("Nonexistent") == []


def test_in_category_returns_copies(catalog):
    catalog.in_category("Fasteners")[0]["name"] = "MUTATED"
    assert all(r["name"] != "MUTATED" for r in catalog.all())


# ------------------------------------------------------------ row shaping


def test_compact_row_truncates_long_description(catalog):
    row = catalog.get("P-0061")
    out = compact_row(row)
    assert _size(out) <= 600
    assert out["description"].endswith("...")
    assert len(out["description"]) == 200
    assert set(out) == {
        "id", "code", "name", "category", "description",
        "price", "currency", "uom", "stock",
    }
    assert out["id"] == "P-0061"
    assert len(row["description"]) > 3000  # input untouched


def test_compact_row_keeps_short_description_and_nulls(catalog):
    row = catalog.get("P-0053")
    out = compact_row(row)
    assert out["price"] is None
    assert out["description"] == row["description"]


def test_choice_row_is_slim(catalog):
    out = choice_row(catalog.get("P-0001"))
    assert list(out) == ["id", "code", "name", "price", "currency", "uom"]
    assert out["id"] == "P-0001"
    assert out["currency"] == "MYR"  # a choice says its currency, so prices are not shown as "$"


# -------------------------------------------------------------------- fit


def test_fit_keeps_small_result_unchanged():
    result = {"status": "ok", "items": [{"id": "P-0001", "name": "Bolt"}]}
    out = fit(result)
    assert out == result
    assert "truncated" not in out


def test_fit_shrinks_oversized_result_under_cap(catalog):
    row = catalog.get("P-0061")
    out = fit(row)
    assert _size(out) <= 2000
    assert out["truncated"] is True
    assert out["id"] == "P-0061"
    assert out["name"] == row["name"]  # descriptions go first
    assert out["description"].endswith("...")


def test_fit_never_returns_over_cap_for_any_row(catalog):
    for row in catalog.all():
        out = fit(row)
        assert _size(out) <= 2000, row["id"]
        if _size(row) <= 2000:
            assert out == row
        else:
            assert out["truncated"] is True


def test_five_choices_fit_on_worst_case(catalog):
    longest = sorted(catalog.all(), key=lambda r: len(r["name"]), reverse=True)[:5]
    result = {
        "status": "needs_clarification",
        "question": "Which of these products do you mean? " + "x" * 300,
        "choices": [choice_row(r) for r in longest],
    }
    out = fit(result)
    assert _size(out) <= 2000
    assert len(out["choices"]) == 5
    assert [c["id"] for c in out["choices"]] == [r["id"] for r in longest]


def test_fit_keeps_all_five_long_choices():
    choices = [{"id": f"P-{i}", "name": "n" * 600} for i in range(5)]
    result = {"status": "needs_clarification", "choices": choices}
    out = fit(result)
    assert _size(out) <= 2000
    assert out["truncated"] is True
    assert len(out["choices"]) == 5
    assert [c["id"] for c in out["choices"]] == [f"P-{i}" for i in range(5)]
    assert all(c["name"].endswith("...") for c in out["choices"])
    assert "omitted_items" not in out


def test_fit_trims_long_list_and_records_omitted_items(catalog):
    rows = [compact_row(r) for r in catalog.all()[:60]]
    result = {"status": "ok", "results": rows}
    assert _size(result) > 2000
    out = fit(result)
    assert _size(out) <= 2000
    assert out["truncated"] is True
    assert out["omitted_items"] > 0
    assert len(out["results"]) + out["omitted_items"] == 60
    assert out["results"][0]["id"] == rows[0]["id"]  # trims from the tail


def test_fit_shrinks_descriptions_before_other_strings():
    result = {"name": "n" * 500, "description": "d" * 1800, "id": "P-1"}
    out = fit(result)
    assert _size(out) <= 2000
    assert out["name"] == "n" * 500
    assert out["description"].endswith("...")
    assert len(out["description"]) < 1800


def test_fit_then_shrinks_longest_other_string():
    result = {"a": "a" * 1500, "b": "b" * 900, "c": "short"}
    out = fit(result)
    assert _size(out) <= 2000
    assert out["truncated"] is True
    assert out["c"] == "short"
    assert out["a"].endswith("...")
    assert len(out["a"]) < 1500
    assert out["b"] == "b" * 900


def test_fit_does_not_mutate_input(catalog):
    for result in (
        catalog.get("P-0061"),
        {"results": [compact_row(r) for r in catalog.all()[:60]]},
        {"choices": [{"id": str(i), "name": "n" * 600} for i in range(5)]},
    ):
        before = copy.deepcopy(result)
        fit(result)
        assert result == before


def test_fit_trims_escaped_characters_without_wiping_them():
    # each of these characters costs 6 characters of JSON ("\\uXXXX")
    out = fit({"description": "\u00e9" * 1200, "id": "P-1"})
    assert _size(out) <= 2000
    assert out["truncated"] is True
    assert len(out["description"]) > 250  # about (2000 - overhead) / 6 characters survive
    assert _size(out) > 1900  # trimmed to the cap, not far below it
    assert out["description"].startswith("\u00e9" * 250)
    assert out["description"].endswith("...")


def test_fit_trims_escaped_description_next_to_other_text():
    out = fit({"description": "\u00e9" * 1200, "name": "n" * 300, "id": "P-1"})
    assert _size(out) <= 2000
    assert out["name"] == "n" * 300  # descriptions go first
    assert len(out["description"]) > 200
    assert _size(out) > 1900


def test_fit_drops_rows_only_after_strings_reach_their_floor(catalog):
    rows = [
        {"id": f"P-{i:04d}", "name": f"Hex Bolt Number {i}", "description": "d" * 100}
        for i in range(80)
    ]
    out = fit({"items": rows})
    kept = out["items"]
    assert _size(out) <= 2000
    assert out["truncated"] is True
    assert 0 < len(kept) < 80
    assert out["omitted_items"] == 80 - len(kept)
    for kept_row, original in zip(kept, rows):  # trimmed from the tail
        assert kept_row["id"] == original["id"]
        assert kept_row["name"] == original["name"]  # ids and short names never become "..."
        assert kept_row["description"] == "..."


def test_fit_unshrinkable_result_returns_error_fallback():
    out = fit({f"key_{i}": i for i in range(500)})
    assert out == {"truncated": True, "error": "result too large to return"}


def test_fit_unshrinkable_choices_return_error_fallback():
    out = fit({"choices": [{f"k{i}": i for i in range(300)} for _ in range(5)]})
    assert out == {"truncated": True, "error": "result too large to return"}


def test_fit_respects_custom_cap():
    out = fit({"description": "d" * 500}, max_chars=100)
    assert _size(out) <= 100
    assert out["truncated"] is True
