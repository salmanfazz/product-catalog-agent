"""The UI's pure helpers: clarification choices from a tool message, and the shortlist table."""
from __future__ import annotations

import json

import pytest
from langchain.messages import AIMessage, HumanMessage, ToolMessage

from agent_app.services import Catalog
from agent_app.state import shortlist_totals
from agent_app.ui_helpers import (
    ALL_CATEGORIES,
    catalog_categories,
    catalog_rows,
    choice_label,
    choice_message,
    choices_from_tool_message,
    clarification_groups,
    reply_markdown,
    shortlist_rows,
    shortlist_totals_text,
)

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


def clarification(question="Which one did you mean?", choices=CHOICES):
    return json.dumps({"status": "needs_clarification", "question": question, "choices": choices})


def test_clarification_groups_one_per_clarification_headed_by_its_query():
    turn = [
        HumanMessage("add 3 hex bolt m12 and 2 hex bolt m8 and a wrench"),
        AIMessage("", tool_calls=[{"name": "search_products", "args": {"query": "hex bolt m12", "quantity": 3}, "id": "s1"},
                                  {"name": "search_products", "args": {"query": "hex bolt m8"}, "id": "s2"},
                                  {"name": "search_products", "args": {"query": "wrench"}, "id": "s3"}]),
        ToolMessage(json.dumps({"status": "selected", "product": {"id": "P-0001"}}), tool_call_id="s1"),
        ToolMessage(clarification(), tool_call_id="s2"),
        ToolMessage(clarification(choices=CHOICES[::-1]), tool_call_id="s3"),
        AIMessage("", tool_calls=[{"name": "add_to_shortlist", "args": {"items": []}, "id": "a1"}]),
        ToolMessage(json.dumps({"items": [], "message": "Added 1 of 1 items."}), tool_call_id="a1"),
        AIMessage("Added one; two need a choice."),
    ]

    assert clarification_groups(turn) == [
        {"heading": 'Choices for "hex bolt m8"', "query": "hex bolt m8", "choices": CHOICES},
        {"heading": 'Choices for "wrench"', "query": "wrench", "choices": CHOICES[::-1]},
    ]


def test_clarification_group_without_a_matching_call_is_headed_by_the_question():
    turn = [ToolMessage(clarification(question="Which bolt?"), tool_call_id="unknown"),
            ToolMessage(clarification(question=None), tool_call_id="also-unknown")]

    groups = clarification_groups(turn)
    assert [group["heading"] for group in groups] == ["Which bolt?", "Which one did you mean?"]
    assert [group["query"] for group in groups] == [None, None]


def test_choice_message_names_the_query_when_it_is_known():
    assert choice_message("P-0002", "hex bolt hd") == 'I choose P-0002 for "hex bolt hd"'
    assert choice_message("P-0002", None) == "I choose P-0002"


def test_no_clarification_groups_in_a_turn_without_one():
    assert clarification_groups([HumanMessage("hi"), AIMessage("Hello.")]) == []
    assert clarification_groups([]) == []


def test_choice_label_shows_id_name_and_price():
    assert choice_label(CHOICES[0]) == "P-0004: Hex Bolt M8, 0.95 per PCS"
    assert choice_label(CHOICES[1]) == "P-0005: Hex Bolt M10, price unavailable"


def test_choice_label_shows_the_currency_the_row_gives():
    assert choice_label({**CHOICES[0], "currency": "MYR"}) == "P-0004: Hex Bolt M8, 0.95 MYR per PCS"
    assert choice_label({**CHOICES[1], "currency": "MYR"}) == "P-0005: Hex Bolt M10, price unavailable"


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


# ---------------------------------------------------------------- catalog_rows and catalog_categories

PRODUCTS = Catalog().all()


def product(product_id, category="Fasteners", price=1.5, currency="MYR", stock=10, **extra):
    return {"id": product_id, "code": f"C-{product_id}", "name": f"Name {product_id}", "category": category,
            "description": "not shown", "price": price, "currency": currency, "uom": "PCS", "stock": stock, **extra}


def test_catalog_rows_lists_every_product_with_the_browser_columns():
    rows = catalog_rows(PRODUCTS)

    assert len(rows) == len(PRODUCTS) == 63
    assert all(list(row) == ["id", "code", "name", "category", "price", "unit", "stock"] for row in rows)
    assert catalog_rows(PRODUCTS, ALL_CATEGORIES) == rows
    assert catalog_rows(PRODUCTS, None) == rows


@pytest.mark.parametrize("category", ["Fasteners", "Cables & Wiring", "Electricals"])
def test_catalog_rows_filters_by_category(category):
    expected = sorted(row["id"] for row in PRODUCTS if row["category"] == category)

    rows = catalog_rows(PRODUCTS, category)

    assert [row["id"] for row in rows] == expected
    assert {row["category"] for row in rows} == {category}
    assert len(rows) == {"Fasteners": 9, "Cables & Wiring": 13, "Electricals": 4}[category]


def test_catalog_rows_formats_price_and_stock():
    rows = catalog_rows([product("P-1", price=1.85, stock=420), product("P-2", price=None, stock=None),
                         product("P-3", price=185.0, stock=0), product("P-4", price=2, currency=None)])

    assert [(row["price"], row["stock"]) for row in rows] == [
        ("1.85 MYR", "420"), ("unavailable", "unknown"), ("185.00 MYR", "0"), ("2.00", "10")]
    assert rows[0] == {"id": "P-1", "code": "C-P-1", "name": "Name P-1", "category": "Fasteners",
                       "price": "1.85 MYR", "unit": "PCS", "stock": "420"}


def test_catalog_rows_on_the_real_data_shows_null_price_null_stock_and_zero_stock():
    by_id = {row["id"]: row for row in catalog_rows(PRODUCTS)}

    assert by_id["P-0053"]["price"] == "unavailable"
    assert by_id["P-0008"]["stock"] == "unknown"
    assert by_id["P-0028"]["stock"] == "0"


def test_catalog_rows_sorted_by_category_then_id_and_input_untouched():
    products = [product("P-9", category="B"), product("P-2", category="B"), product("P-5", category="A")]
    before = [dict(row) for row in products]

    assert [(row["category"], row["id"]) for row in catalog_rows(products)] == [("A", "P-5"), ("B", "P-2"), ("B", "P-9")]
    assert products == before
    real = [(row["category"], row["id"]) for row in catalog_rows(PRODUCTS)]
    assert real == sorted(real)


def test_catalog_categories_are_the_sorted_real_names():
    assert catalog_categories(PRODUCTS) == sorted({row["category"] for row in PRODUCTS})
    assert catalog_categories([product("P-1", category="B"), product("P-2", category="A"),
                               product("P-3", category="B")]) == ["A", "B"]
    assert catalog_categories([]) == []


def test_reply_markdown_keeps_one_item_per_line():
    text = "The catalog categories are:\nFasteners\nHand Tools\nPlumbing"
    # A single line break is otherwise joined into one run of text by markdown.
    assert reply_markdown(text) == "The catalog categories are:  \nFasteners  \nHand Tools  \nPlumbing"


def test_reply_markdown_leaves_bullets_and_paragraphs_readable():
    text = "Categories:\n\n- Fasteners\n- Hand Tools"
    shown = reply_markdown(text)
    assert [line.rstrip() for line in shown.split("\n")] == ["Categories:", "", "- Fasteners", "- Hand Tools"]


def test_reply_markdown_shows_a_dollar_sign_literally():
    assert reply_markdown("costs $5") == "costs \\$5"
    assert reply_markdown("no change here") == "no change here"


def test_choices_from_a_category_listing_are_clickable_too():
    content = json.dumps({"status": "category_listing", "categories": ["Fasteners"], "count": 3, "choices": CHOICES})

    assert choices_from_tool_message(content) == CHOICES
