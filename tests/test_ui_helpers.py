"""The UI's pure helpers: clarification choices from a tool message, and the shortlist table."""
from __future__ import annotations

import json

import pytest

from agent_app.state import shortlist_totals
from agent_app.ui_helpers import choice_label, choices_from_tool_message, shortlist_rows, shortlist_totals_text

CHOICES = [
    {"id": "P-0004", "code": "FST-HB-M8", "name": "Hex Bolt M8", "price": 0.95, "uom": "PCS", "score": 0.61},
    {"id": "P-0005", "code": "FST-HB-M10", "name": "Hex Bolt M10", "price": None, "uom": "PCS", "score": 0.55},
]


def line(product_id, quantity, unit_price, currency="MYR", name=None):
    return {"product_id": product_id, "name": name or f"Item {product_id}", "quantity": quantity,
            "unit_price": unit_price, "currency": currency}


# ---------------------------------------------------------------- choices_from_tool_message


def test_choices_from_a_clarification():
    content = json.dumps({"status": "needs_clarification", "confidence": 0.61,
                          "question": "Which one did you mean?", "choices": CHOICES})

    assert choices_from_tool_message(content) == CHOICES


def test_no_choices_from_a_selected_result():
    content = json.dumps({"status": "selected", "confidence": 0.9, "choices": CHOICES,
                          "product": {"id": "P-0004", "name": "Hex Bolt M8"}})

    assert choices_from_tool_message(content) == []


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "",
        None,
        42,
        json.dumps(["needs_clarification"]),
        json.dumps({"status": "needs_clarification"}),
        json.dumps({"status": "needs_clarification", "choices": "P-0004"}),
        json.dumps({"status": "needs_clarification", "choices": [{"name": "no id"}, "P-0004"]}),
        json.dumps({"status": "no_results", "suggestions": ["Fasteners"]}),
    ],
)
def test_malformed_or_other_content_gives_no_choices(content):
    assert choices_from_tool_message(content) == []


def test_choices_without_an_id_are_dropped():
    content = json.dumps({"status": "needs_clarification", "choices": [{"name": "no id"}, CHOICES[0]]})

    assert choices_from_tool_message(content) == [CHOICES[0]]


def test_choice_label_shows_id_name_and_price():
    assert choice_label(CHOICES[0]) == "P-0004: Hex Bolt M8, 0.95 per PCS"
    assert choice_label(CHOICES[1]) == "P-0005: Hex Bolt M10, price unavailable"


# ---------------------------------------------------------------- shortlist_rows and totals


def test_shortlist_rows_with_prices():
    state = {"shortlist": [line("P-0001", 3, 1.85, name="Hex Bolt M12 x 50mm")], "pending": {}}

    assert shortlist_rows(state) == [
        {"id": "P-0001", "name": "Hex Bolt M12 x 50mm", "quantity": 3, "unit price": "1.85 MYR", "line total": "5.55 MYR"}
    ]
    assert shortlist_totals_text(state) == "Total: 5.55 MYR"


def test_null_price_shows_unavailable_and_is_counted_in_the_totals_text():
    state = {"shortlist": [line("P-0001", 3, 1.85), line("P-0009", 2, None, currency=None)], "pending": {}}

    rows = shortlist_rows(state)

    assert rows[1]["unit price"] == "unavailable"
    assert rows[1]["line total"] == "unavailable"
    assert rows[1]["quantity"] == 2
    assert shortlist_totals_text(state) == "Total: 5.55 MYR. 1 item has no price and is not included."


def test_only_unpriced_items():
    state = {"shortlist": [line("P-0009", 2, None), line("P-0010", 1, None)], "pending": {}}

    assert shortlist_totals_text(state) == "Total: no priced items. 2 items have no price and are not included."


@pytest.mark.parametrize("state", [{"shortlist": [], "pending": {}}, {}, {"shortlist": None}])
def test_empty_shortlist(state):
    assert shortlist_rows(state) == []
    assert shortlist_totals_text(state) == "Shortlist is empty"


def test_mixed_currencies_are_totalled_separately():
    state = {"shortlist": [line("P-0001", 3, 1.85), line("P-0002", 2, 0.1, currency="USD"),
                           line("P-0003", 1, 0.2, currency="USD")]}

    assert [row["line total"] for row in shortlist_rows(state)] == ["5.55 MYR", "0.20 USD", "0.20 USD"]
    assert shortlist_totals_text(state) == "Total: 5.55 MYR, 0.40 USD"


def test_shortlist_totals_is_the_arithmetic_get_shortlist_uses():
    lines = [line("P-0001", 3, 1.85), line("P-0002", 7, None, currency=None),
             line("P-0003", 2, 0.1, currency="USD"), line("P-0004", 3, 0.1, currency=None),
             line("P-0005", 1, 0.2, currency="USD")]

    assert shortlist_totals(lines) == ({"MYR": 5.55, "USD": 0.4, "unknown": 0.3}, ["P-0002"])
