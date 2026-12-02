"""The four tools, invoked the way the agent invokes them: a tool-call dict through `ainvoke`,
with injected state passed in `args`. No LLM, no embedding model.

Search outcomes come from a stub search object (a fixed `Decision`), so no test depends on the
shipped thresholds; one test drives a real `HybridSearch` with an explicit config and the fake
embedder.
"""
from __future__ import annotations

import inspect
import json
import threading
import time

import pytest
from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from agent_app.search import Decision, Hit, HybridSearch, SearchConfig
from agent_app.services import MAX_TOOL_CHARS, Catalog, choice_row, compact_row
from agent_app.state import CatalogAgentState, Replace, add_shortlist_items, merge_pending
from agent_app.tools import HOW_MANY, build_tools
from tests.conftest import FakeEmbedder
from tests.scripted_model import ScriptedChatModel

ODD_QUANTITIES = [0, -3, 2.5, "5", True, 10**9]


class StubSearch:
    """Returns a fixed Decision and records where `decide` ran."""

    def __init__(self, status: str, scored: list[tuple[str, float]] = ()) -> None:
        self.decision = Decision(status, [Hit(pid, score, 0.0, 0.0, False) for pid, score in scored])
        self.calls: list[tuple[str, str | None, int]] = []

    def decide(self, query: str, category: str | None = None) -> Decision:
        self.calls.append((query, category, threading.get_ident()))
        return self.decision


class PickPerQuery:
    """Auto-selects a fixed product for each query."""

    def __init__(self, picks: dict[str, str]) -> None:
        self.picks = picks

    def decide(self, query: str, category: str | None = None) -> Decision:
        return Decision("selected", [Hit(self.picks[query], 0.9, 0.0, 0.0, False)])


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return Catalog()


def tools(catalog: Catalog, search=None) -> dict:
    return {t.name: t for t in build_tools(catalog, search or StubSearch("no_results"))}


async def run(tool, args: dict, call_id: str = "call-1"):
    return await tool.ainvoke({"type": "tool_call", "name": tool.name, "id": call_id, "args": args})


def message_payload(command: Command, call_id: str = "call-1") -> dict:
    """The one ToolMessage in a Command's update, checked against the cap, decoded."""
    assert isinstance(command, Command)
    (message,) = command.update["messages"]
    assert isinstance(message, ToolMessage) and message.tool_call_id == call_id
    assert len(message.content) <= MAX_TOOL_CHARS
    return json.loads(message.content)


def tool_message_payload(message: ToolMessage) -> dict:
    assert isinstance(message, ToolMessage)
    assert len(message.content) <= MAX_TOOL_CHARS
    return json.loads(message.content)


def line(catalog: Catalog, product_id: str, quantity: int) -> dict:
    row = catalog.get(product_id)
    return {
        "product_id": product_id,
        "name": row["name"],
        "quantity": quantity,
        "unit_price": row["price"],
        "currency": row["currency"],
    }


def add_args(items: list[dict], replace: bool | None = None, pending: dict | None = None) -> dict:
    args = {"items": items, "state": {"shortlist": [], "pending": pending or {}}}
    if replace is not None:
        args["replace"] = replace
    return args


# ---------------------------------------------------------------- search_products


async def test_search_selected_updates_state(catalog):
    stub = StubSearch("selected", [("P-0001", 0.9149), ("P-0002", 0.41)])
    command = await run(tools(catalog, stub)["search_products"], {"query": "hex bolt m12", "quantity": 5})

    payload = message_payload(command)
    assert payload == {
        "status": "selected",
        "confidence": 0.91,
        "product": {**compact_row(catalog.get("P-0001")), "score": 0.91},
        "note": payload["note"],
    }
    assert_selected_note(payload["note"], "P-0001", "5")
    assert command.update["selected_product"] == compact_row(catalog.get("P-0001"))
    assert command.update["pending"] == {"hex bolt m12": None}
    assert stub.calls[0][:2] == ("hex bolt m12", None)


async def test_search_clarification_returns_five_choices_and_sets_pending(catalog):
    scored = [("P-0001", 0.52), ("P-0002", 0.5), ("P-0003", 0.47), ("P-0004", 0.4), ("P-0005", 0.333), ("P-0006", 0.2)]
    command = await run(
        tools(catalog, StubSearch("needs_clarification", scored))["search_products"],
        {"query": "bolt", "quantity": 3},
    )

    payload = message_payload(command)
    assert payload["status"] == "needs_clarification"
    assert payload["confidence"] == 0.52
    assert payload["question"] == "Which one did you mean?"
    assert payload["choices"] == [
        {**choice_row(catalog.get(pid)), "score": round(score, 2)} for pid, score in scored[:5]
    ]
    assert command.update["pending"] == {
        "bolt": {"quantity": 3, "choices": ["P-0001", "P-0002", "P-0003", "P-0004", "P-0005"]}
    }
    assert "selected_product" not in command.update
    assert_clarify_note(payload["note"])  # resolved items of the same request are added before replying


def assert_clarify_note(note: str) -> None:
    """The load-bearing parts: add the other selected items in one call before replying; this one later."""
    assert note.startswith("Before replying, add any other items")
    assert '"selected"' in note and "one add_to_shortlist call" in note and "after the user picks" in note


def assert_selected_note(note: str, product_id: str, quantity: str) -> None:
    assert f"include {product_id} with quantity {quantity}" in note
    assert "before replying" in note and "even if another item still needs a choice" in note


@pytest.mark.parametrize(("quantity", "shown"), [(5, "5"), (0, "0"), (2.5, "2.5"), ("5", '"5"'),
                                                 ("5" * 3000, "as the user gave it")])
async def test_selected_with_a_quantity_says_to_add_it_before_replying(catalog, quantity, shown):
    stub = StubSearch("selected", [("P-0053", 0.9)])
    payload = message_payload(await run(tools(catalog, stub)["search_products"],
                                        {"query": "steel toe boots size 7", "quantity": quantity}))

    assert payload["status"] == "selected"
    assert_selected_note(payload["note"], "P-0053", shown)
    assert "5" * 50 not in json.dumps(payload)


async def test_plain_searches_and_no_results_carry_no_note(catalog):
    for status, args in (("selected", {"query": "bolt"}), ("needs_clarification", {"query": "bolt"}),
                         ("no_results", {"query": "bolt"}), ("no_results", {"query": "bolt", "quantity": 5})):
        stub = StubSearch(status, [] if status == "no_results" else [("P-0001", 0.6), ("P-0002", 0.55)])
        payload = message_payload(await run(tools(catalog, stub)["search_products"], args))
        assert "note" not in payload, (status, args)


async def test_clarification_with_an_invalid_quantity_has_only_the_quantity_note(catalog):
    stub = StubSearch("needs_clarification", [("P-0001", 0.5), ("P-0002", 0.45)])
    payload = message_payload(await run(tools(catalog, stub)["search_products"], {"query": "bolt", "quantity": 0}))

    assert "not kept" in payload["quantity_note"] and "note" not in payload


async def test_search_without_quantity_leaves_pending_untouched(catalog):
    for status in ("needs_clarification", "no_results"):
        stub = StubSearch(status, [] if status == "no_results" else [("P-0001", 0.6), ("P-0002", 0.55)])
        command = await run(tools(catalog, stub)["search_products"], {"query": "bolt"})
        assert "pending" not in command.update, status


async def test_selected_search_deletes_its_pending_key_even_without_quantity(catalog):
    stub = StubSearch("selected", [("P-0001", 0.9)])
    command = await run(tools(catalog, stub)["search_products"], {"query": "bolt"})

    assert command.update["pending"] == {"bolt": None}
    stale = {"bolt": {"quantity": 5, "choices": ["P-0001", "P-0002"]}, "pipe": {"quantity": 1, "choices": ["P-0040"]}}
    assert merge_pending(stale, command.update["pending"]) == {"pipe": stale["pipe"]}
    assert merge_pending({}, command.update["pending"]) == {}  # deleting an absent key is a no-op


@pytest.mark.parametrize("quantity", ODD_QUANTITIES)
async def test_search_with_invalid_quantity_does_not_set_pending(catalog, quantity):
    stub = StubSearch("needs_clarification", [("P-0001", 0.5), ("P-0002", 0.45)])
    command = await run(tools(catalog, stub)["search_products"], {"query": "bolt", "quantity": quantity})

    payload = message_payload(command)
    assert payload["status"] == "needs_clarification"
    assert "pending" not in command.update
    assert "not valid" in payload["quantity_note"] and "not kept" in payload["quantity_note"]
    assert "1 to 10,000" in payload["quantity_note"]
    assert "after the user picks" not in payload["quantity_note"]  # the prompt decides when to ask


async def test_clarification_has_no_quantity_note_when_quantity_is_valid_or_absent(catalog):
    stub = StubSearch("needs_clarification", [("P-0001", 0.5), ("P-0002", 0.45)])
    search_products = tools(catalog, stub)["search_products"]
    for args in ({"query": "bolt", "quantity": 5}, {"query": "bolt"}, {"query": "bolt", "quantity": None}):
        assert "quantity_note" not in message_payload(await run(search_products, args)), args


def test_search_description_says_what_to_do_after_the_pick(catalog):
    description = " ".join(tools(catalog)["search_products"].description.split())
    assert "call get_product_details for the picked id, then add_to_shortlist with the remembered quantity" in description


async def test_clarification_worst_case_with_quantity_note_keeps_five_choices(catalog):
    longest = sorted(catalog.all(), key=lambda row: len(json.dumps(choice_row(row))), reverse=True)[:5]
    stub = StubSearch("needs_clarification", [(row["id"], 0.123456789) for row in longest])
    command = await run(
        tools(catalog, stub)["search_products"],
        {"query": "x" * 300, "quantity": "5" * 3000, "category": "Electrical"},
    )

    payload = message_payload(command)
    assert len(payload["choices"]) == 5
    assert "not kept" in payload["quantity_note"]
    assert "5" * 50 not in json.dumps(payload)  # the bad value itself is not echoed


async def test_search_no_results_has_suggestions(catalog):
    command = await run(tools(catalog, StubSearch("no_results"))["search_products"], {"query": "unicorn saddle"})

    payload = message_payload(command)
    assert payload["status"] == "no_results"
    assert isinstance(payload["message"], str) and payload["message"]
    assert payload["suggestions"] == sorted(catalog.categories())  # all ten real names
    assert len(payload["suggestions"]) == 10
    assert "category_note" not in payload
    assert set(command.update) == {"messages"}


@pytest.mark.parametrize("category", ["", " ", None])
async def test_blank_category_searches_every_category(catalog, category):
    stub = StubSearch("needs_clarification", [("P-0001", 0.5), ("P-0002", 0.45)])
    payload = message_payload(await run(tools(catalog, stub)["search_products"], {"query": "bolt", "category": category}))

    assert stub.calls[0][:2] == ("bolt", None)
    assert payload["status"] == "needs_clarification" and "category_note" not in payload


@pytest.mark.parametrize("status", ["needs_clarification", "no_results"])
@pytest.mark.parametrize("category", ["all", "Bolts", "Electricalz"])
async def test_unknown_category_searches_every_category_with_a_note(catalog, category, status):
    stub = StubSearch(status, [] if status == "no_results" else [("P-0001", 0.5), ("P-0002", 0.45)])
    payload = message_payload(await run(tools(catalog, stub)["search_products"],
                                        {"query": "hex bolt m12", "category": category}))

    assert stub.calls[0][:2] == ("hex bolt m12", None)
    assert payload["status"] == status
    assert payload["category_note"] == f"No category named '{category}'; searched all categories."
    if status == "no_results":
        assert "in category" not in payload["message"]  # it was not searched in that category


async def test_known_category_is_passed_on_without_a_note(catalog):
    stub = StubSearch("needs_clarification", [("P-0032", 0.5), ("P-0033", 0.45)])
    payload = message_payload(await run(tools(catalog, stub)["search_products"],
                                        {"query": "led panel", "category": " electrical "}))

    assert stub.calls[0][:2] == ("led panel", "electrical")
    assert "category_note" not in payload


async def test_no_results_worst_case_keeps_all_ten_suggestions_and_the_note(catalog):
    command = await run(tools(catalog, StubSearch("no_results"))["search_products"],
                        {"query": "q" * 5000, "category": "c" * 5000})

    payload = message_payload(command)
    assert payload["suggestions"] == sorted(catalog.categories())
    assert payload["category_note"].startswith("No category named 'ccc") and len(payload["category_note"]) < 120


async def test_clarification_worst_case_with_both_notes_keeps_five_choices(catalog):
    longest = sorted(catalog.all(), key=lambda row: len(json.dumps(choice_row(row))), reverse=True)[:5]
    stub = StubSearch("needs_clarification", [(row["id"], 0.123456789) for row in longest])
    command = await run(
        tools(catalog, stub)["search_products"],
        {"query": "x" * 5000, "quantity": "5" * 3000, "category": "c" * 5000},
    )

    payload = message_payload(command)
    assert len(payload["choices"]) == 5
    assert "not kept" in payload["quantity_note"] and "searched all categories" in payload["category_note"]


async def test_search_is_a_coroutine_function(catalog):
    stub = StubSearch("no_results")
    search_products = tools(catalog, stub)["search_products"]

    assert inspect.iscoroutinefunction(search_products.coroutine)
    await run(search_products, {"query": "drill", "category": "Power Tools"})
    query, category, thread_id = stub.calls[0]
    assert (query, category) == ("drill", "Power Tools")
    assert thread_id != threading.get_ident()  # decide ran in a worker thread (asyncio.to_thread)


async def test_search_scores_and_confidence_are_rounded(catalog):
    stub = StubSearch("needs_clarification", [("P-0010", 0.876543), ("P-0011", 0.123456)])
    payload = message_payload(await run(tools(catalog, stub)["search_products"], {"query": "cable"}))

    assert payload["confidence"] == 0.88
    assert [choice["score"] for choice in payload["choices"]] == [0.88, 0.12]


@pytest.mark.parametrize("category", ["Electrical", "c" * 5000], ids=["known-category", "every-note"])
async def test_clarification_worst_case_fits_with_all_five_choices(catalog, category):
    longest = sorted(catalog.all(), key=lambda row: len(json.dumps(choice_row(row))), reverse=True)[:5]
    stub = StubSearch("needs_clarification", [(row["id"], 0.123456789) for row in longest])
    command = await run(
        tools(catalog, stub)["search_products"],
        {"query": "x" * 300, "quantity": 10_000, "category": category},
    )

    payload = message_payload(command)
    assert len(payload["choices"]) == 5
    assert "truncated" not in payload
    assert_clarify_note(payload["note"])
    assert ("category_note" in payload) == (category != "Electrical")
    assert all(choice["score"] == 0.12 for choice in payload["choices"])
    assert all(choice["currency"] == "MYR" for choice in payload["choices"])


async def test_search_with_real_hybrid_search_and_explicit_config(catalog):
    always_select = HybridSearch(catalog, SearchConfig(floor=0.0, margin=0.0), embedder=FakeEmbedder())
    search_products = tools(catalog, always_select)["search_products"]

    selected = message_payload(await run(search_products, {"query": "FST-HB-M12X50"}))
    assert (selected["status"], selected["product"]["id"]) == ("selected", "P-0001")
    assert 0 < selected["confidence"] <= 1

    nothing = message_payload(await run(search_products, {"query": "!!!"}))
    assert nothing["status"] == "no_results"


# ---------------------------------------------------------------- get_product_details


async def test_p0061_details_within_2000_chars(catalog):
    command = await run(tools(catalog)["get_product_details"], {"product_id": "P-0061"})

    payload = message_payload(command)
    row = catalog.get("P-0061")
    assert payload["truncated"] is True
    assert payload["description"] and payload["description"] != row["description"]
    for key in ("id", "name", "price", "stock", "currency", "uom"):
        assert payload[key] == row[key]


async def test_details_unknown_id_is_graceful(catalog):
    command = await run(tools(catalog)["get_product_details"], {"product_id": "P-9999"})

    payload = message_payload(command)
    assert payload["status"] == "not_found"
    assert "P-9999" in payload["message"] and "search_products" in payload["message"]
    assert set(command.update) == {"messages"}  # state untouched


async def test_details_sets_selected_product(catalog):
    command = await run(tools(catalog)["get_product_details"], {"product_id": "P-0001"})

    payload = message_payload(command)
    assert {key: value for key, value in payload.items() if key != "note"} == catalog.get("P-0001")
    assert command.update["selected_product"] == compact_row(catalog.get("P-0001"))


def assert_not_pending_note(note: str) -> None:
    assert note.startswith("No quantity is pending for this product.")
    assert "end the reply without asking anything" in note
    assert "for_query" not in note and "remembered" not in note  # no add for any pending entry


def assert_pending_note(note: str, product_id: str, quantity: int, query: str) -> None:
    assert note.startswith(f'Quantity {quantity} is remembered for "{query}".')
    # conditional: add only for a pick from that question's choices; a question about it ends the reply
    assert "Only if the user's message chose this product" in note
    assert f'add_to_shortlist with {product_id}, quantity {quantity} and for_query "{query}"' in note
    assert f'"what is {product_id}"' in note  # the example of a look, so a mention is not taken as a pick
    assert "give the details and end the reply" in note


def details_args(product_id: str, pending: dict | None = None, said: str | None = None) -> dict:
    messages = [HumanMessage(said)] if said else []
    return {"product_id": product_id, "state": {"shortlist": [], "pending": pending or {}, "messages": messages}}


async def test_details_note_names_the_pending_add(catalog):
    pending = {"mcb": {"quantity": 2, "choices": ["P-0023", "P-0025"]},
               "valve": {"quantity": 1, "choices": ["P-0061"]}}
    payload = message_payload(await run(tools(catalog)["get_product_details"], details_args("P-0025", pending)))

    assert_pending_note(payload["note"], "P-0025", 2, "mcb")
    assert {key: value for key, value in payload.items() if key != "note"} == catalog.get("P-0025")


@pytest.mark.parametrize("pending", [{}, {"valve": {"quantity": 1, "choices": ["P-0061"]}}, {"odd": "not a dict"}],
                         ids=["none", "other-product", "malformed"])
async def test_details_note_without_pending_says_to_stop_unless_asked_to_add(catalog, pending):
    payload = message_payload(await run(tools(catalog)["get_product_details"], details_args("P-0025", pending)))

    assert_not_pending_note(payload["note"])


@pytest.mark.parametrize(("said", "query"), [
    ('I choose P-0025 for "circuit breaker"', "circuit breaker"),
    ("I choose P-0025 for the Circuit Breaker one", "circuit breaker"),
    ('I choose P-0025 for " MCB "', "mcb"),  # quoted, compared after strip + casefold
    ("I choose P-0025", "mcb"),  # no query named: the first entry
])
async def test_details_note_names_the_entry_the_user_named(catalog, said, query):
    pending = {"mcb": {"quantity": 2, "choices": ["P-0023", "P-0025"]},
               "circuit breaker": {"quantity": 2, "choices": ["P-0025", "P-0024"]}}
    payload = message_payload(await run(tools(catalog)["get_product_details"], details_args("P-0025", pending, said)))

    assert_pending_note(payload["note"], "P-0025", 2, query)


@pytest.mark.parametrize("said", ['I choose P-0025 for "circuit breaker"', "I choose P-0025 for \u201cCircuit Breaker\u201d",
                                  'I choose P-0025 for "valve"'],
                         ids=["no-such-entry", "curly-quotes", "entry-without-the-id"])
async def test_details_for_a_named_query_with_no_open_entry_get_the_not_pending_note(catalog, said):
    # a stale "mcb" entry (the user ignored its choices) must not turn a later pick into an add of 2
    pending = {"mcb": {"quantity": 2, "choices": ["P-0023", "P-0025"]},
               "valve": {"quantity": 1, "choices": ["P-0061"]}}
    payload = message_payload(await run(tools(catalog)["get_product_details"], details_args("P-0025", pending, said)))

    assert_not_pending_note(payload["note"])


async def test_an_unclosed_curly_quote_flood_is_parsed_quickly(catalog):
    # a pathological message: "for \u201c" repeated to about 100 KB with no closing quote
    pending = {"mcb": {"quantity": 2, "choices": ["P-0023", "P-0025"]}}
    flood = "for \u201c" * 20_000
    started = time.perf_counter()
    payload = message_payload(await run(tools(catalog)["get_product_details"], details_args("P-0025", pending, flood)))

    assert time.perf_counter() - started < 2.0
    assert_pending_note(payload["note"], "P-0025", 2, "mcb")  # no for "X" found: the old fallback


async def test_a_bare_pick_after_one_clarification_still_gets_the_pending_note(catalog):
    pending = {"hex bolt m12 50": {"quantity": 4, "choices": ["P-0001", "P-0002"]}}
    payload = message_payload(await run(tools(catalog)["get_product_details"],
                                        details_args("P-0001", pending, "I choose P-0001")))

    assert_pending_note(payload["note"], "P-0001", 4, "hex bolt m12 50")


async def test_every_product_details_keeps_its_note_within_the_cap(catalog):
    get_product_details = tools(catalog)["get_product_details"]
    long_query = "q" * 5000
    for row in catalog.all():
        plain = message_payload(await run(get_product_details, details_args(row["id"])))
        assert_not_pending_note(plain["note"])
        pending = {long_query: {"quantity": 10_000, "choices": [row["id"]]}}
        noted = message_payload(await run(get_product_details, details_args(row["id"], pending)))
        assert_pending_note(noted["note"], row["id"], 10_000, "q" * 57 + "...")
        assert noted["id"] == row["id"] and noted["price"] == row["price"]


async def test_every_product_details_within_cap_with_price_stock_description(catalog):
    get_product_details = tools(catalog)["get_product_details"]
    for row in catalog.all():
        payload = message_payload(await run(get_product_details, {"product_id": row["id"]}))
        assert payload["id"] == row["id"]
        assert payload["price"] == row["price"] and payload["stock"] == row["stock"]
        assert isinstance(payload["description"], str) and payload["description"]


# ---------------------------------------------------------------- add_to_shortlist


async def test_batch_adds_all_valid_items(catalog):
    items = [{"product_id": "P-0001", "quantity": 5}, {"product_id": "P-0002", "quantity": 3}]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items))

    assert command.update["shortlist"] == [line(catalog, "P-0001", 5), line(catalog, "P-0002", 3)]
    payload = message_payload(command)
    assert payload["items"] == [
        {"product_id": "P-0001", "quantity": 5, "status": "added"},
        {"product_id": "P-0002", "quantity": 3, "status": "added"},
    ]


async def test_partial_failure_adds_good_items_and_reports_bad(catalog):
    items = [
        {"product_id": "P-0001", "quantity": 5},
        {"product_id": "P-0002", "quantity": 0},
        {"product_id": "ZZZ", "quantity": 1},
    ]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items))

    assert command.update["shortlist"] == [line(catalog, "P-0001", 5)]
    payload = message_payload(command)
    assert [(row["product_id"], row["status"]) for row in payload["items"]] == [
        ("P-0001", "added"),
        ("P-0002", "invalid_quantity"),
        ("ZZZ", "unknown_id"),
    ]
    assert "1 to 10,000" in payload["message"] and "search_products" in payload["message"]


@pytest.mark.parametrize("quantity", ODD_QUANTITIES)
async def test_quantity_edge_cases(catalog, quantity):
    command = await run(
        tools(catalog)["add_to_shortlist"], add_args([{"product_id": "P-0001", "quantity": quantity}])
    )

    assert message_payload(command)["items"] == [
        {"product_id": "P-0001", "quantity": quantity, "status": "invalid_quantity"}
    ]
    assert "shortlist" not in command.update


@pytest.mark.parametrize("quantity", [1, 10_000])
async def test_quantity_bounds_are_accepted(catalog, quantity):
    command = await run(
        tools(catalog)["add_to_shortlist"], add_args([{"product_id": "P-0001", "quantity": quantity}])
    )

    assert command.update["shortlist"] == [line(catalog, "P-0001", quantity)]


async def test_unknown_id_is_checked_before_quantity(catalog):
    command = await run(tools(catalog)["add_to_shortlist"], add_args([{"product_id": "ZZZ", "quantity": 0}]))

    assert message_payload(command)["items"][0]["status"] == "unknown_id"


async def test_incomplete_items_are_reported_per_item(catalog):
    items = [{"product_id": "P-0001"}, {"quantity": 2}, {"product_id": "P-0002", "quantity": 1}]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items))

    assert message_payload(command)["items"] == [
        {"product_id": "P-0001", "quantity": None, "status": "invalid_quantity"},
        {"product_id": None, "quantity": 2, "status": "unknown_id"},
        {"product_id": "P-0002", "quantity": 1, "status": "added"},
    ]
    assert command.update["shortlist"] == [line(catalog, "P-0002", 1)]


async def test_null_and_non_string_fields_are_reported_per_item(catalog):
    items = [
        {"product_id": None, "quantity": 1},
        {"product_id": "P-0001", "quantity": None},
        {"product_id": 1, "quantity": 1},
        {"product_id": ["P-0001"], "quantity": 1},
        {"product_id": "P-0003", "quantity": 2},
    ]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items))

    statuses = [row["status"] for row in message_payload(command)["items"]]
    assert statuses == ["unknown_id", "invalid_quantity", "unknown_id", "unknown_id", "added"]
    assert command.update["shortlist"] == [line(catalog, "P-0003", 2)]


async def test_replace_flag_resets_list(catalog):
    existing = [line(catalog, "P-0003", 2)]
    command = await run(
        tools(catalog)["add_to_shortlist"], add_args([{"product_id": "P-0001", "quantity": 4}], replace=True)
    )

    assert command.update["shortlist"] == Replace([line(catalog, "P-0001", 4)])
    assert add_shortlist_items(existing, command.update["shortlist"]) == [line(catalog, "P-0001", 4)]


async def test_replace_with_empty_items_clears_the_shortlist(catalog):
    command = await run(tools(catalog)["add_to_shortlist"], add_args([], replace=True))

    assert command.update["shortlist"] == Replace([])
    assert add_shortlist_items([line(catalog, "P-0003", 2)], command.update["shortlist"]) == []


async def test_replace_with_nothing_valid_keeps_the_shortlist(catalog):
    items = [{"product_id": "ZZZ", "quantity": 1}, {"product_id": "P-0001", "quantity": 0}]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items, replace=True))

    assert "shortlist" not in command.update
    payload = message_payload(command)
    assert [row["status"] for row in payload["items"]] == ["unknown_id", "invalid_quantity"]
    assert "unchanged" in payload["message"]


async def test_nothing_valid_without_replace_does_not_update(catalog):
    command = await run(tools(catalog)["add_to_shortlist"], add_args([{"product_id": "ZZZ", "quantity": 2}]))

    assert set(command.update) == {"messages"}


async def test_add_clears_pending_entries_that_offered_the_added_product(catalog):
    pending = {
        "bolt": {"quantity": 5, "choices": ["P-0001", "P-0002"]},
        "valve": {"quantity": 1, "choices": ["P-0061"]},
    }
    command = await run(
        tools(catalog)["add_to_shortlist"], add_args([{"product_id": "P-0002", "quantity": 5}], pending=pending)
    )

    assert command.update["pending"] == {"bolt": None}
    assert merge_pending(pending, command.update["pending"]) == {"valve": pending["valve"]}


OVERLAPPING_PENDING = {  # "add 5 hex bolt m12 and 3 hex bolt hd": both offer P-0002
    "hex bolt m12": {"quantity": 5, "choices": ["P-0001", "P-0002"]},
    "hex bolt hd": {"quantity": 3, "choices": ["P-0002", "P-0003"]},
    "valve": {"quantity": 1, "choices": ["P-0061"]},
}


@pytest.mark.parametrize(
    ("items", "cleared"),
    [
        ([("P-0002", 5)], ["hex bolt m12"]),  # the entry whose quantity matches
        ([("P-0002", 3)], ["hex bolt hd"]),
        ([("P-0002", 7)], ["hex bolt m12"]),  # no quantity matches: the oldest entry
        ([("P-0002", 3), ("P-0002", 5)], ["hex bolt hd", "hex bolt m12"]),  # one entry per added line
        ([("P-0002", 3), ("P-0002", 3)], ["hex bolt hd", "hex bolt m12"]),
    ],
)
async def test_each_added_line_clears_at_most_one_overlapping_pending_entry(catalog, items, cleared):
    command = await run(
        tools(catalog)["add_to_shortlist"],
        add_args([{"product_id": pid, "quantity": qty} for pid, qty in items], pending=OVERLAPPING_PENDING),
    )

    assert command.update["pending"] == {key: None for key in cleared}
    left = merge_pending(OVERLAPPING_PENDING, command.update["pending"])
    assert set(left) == set(OVERLAPPING_PENDING) - set(cleared)  # the other item keeps its quantity


SAME_QUANTITY_PENDING = {  # "add 5 hex bolt m12 and 5 hex bolt hd": both offer P-0002, both remember 5
    "hex bolt m12": {"quantity": 5, "choices": ["P-0001", "P-0002"]},
    "hex bolt hd": {"quantity": 5, "choices": ["P-0002", "P-0003"]},
    "valve": {"quantity": 5, "choices": ["P-0061"]},
}


@pytest.mark.parametrize("for_query", ["hex bolt hd", "  Hex Bolt HD "])
async def test_for_query_clears_the_clarification_the_pick_answers(catalog, for_query):
    command = await run(tools(catalog)["add_to_shortlist"], add_args(
        [{"product_id": "P-0002", "quantity": 5, "for_query": for_query}], pending=SAME_QUANTITY_PENDING))

    assert command.update["pending"] == {"hex bolt hd": None}  # the newer entry, the one answered
    left = merge_pending(SAME_QUANTITY_PENDING, command.update["pending"])
    assert left["hex bolt m12"] == SAME_QUANTITY_PENDING["hex bolt m12"]  # the older one stays open
    assert command.update["shortlist"] == [line(catalog, "P-0002", 5)]


async def test_without_for_query_an_equal_quantity_tie_clears_the_oldest(catalog):
    command = await run(tools(catalog)["add_to_shortlist"], add_args(
        [{"product_id": "P-0002", "quantity": 5}], pending=SAME_QUANTITY_PENDING))

    assert command.update["pending"] == {"hex bolt m12": None}


@pytest.mark.parametrize("for_query", ["drill", "valve", "", "   ", None, 7, ["hex bolt hd"], {"query": "hex bolt hd"}],
                         ids=["no-entry", "entry-without-the-id", "empty", "blank", "null", "int", "list", "dict"])
async def test_unusable_for_query_falls_back_to_the_old_rule_without_error(catalog, for_query):
    command = await run(tools(catalog)["add_to_shortlist"], add_args(
        [{"product_id": "P-0002", "quantity": 5, "for_query": for_query}], pending=SAME_QUANTITY_PENDING))

    payload = message_payload(command)
    assert payload["items"] == [{"product_id": "P-0002", "quantity": 5, "status": "added"}]  # not echoed
    assert command.update["shortlist"] == [line(catalog, "P-0002", 5)]
    assert command.update["pending"] == {"hex bolt m12": None}


async def test_for_query_does_not_change_whether_a_line_is_added(catalog):
    items = [{"product_id": "P-0002", "quantity": 0, "for_query": "hex bolt hd"},
             {"product_id": "ZZZ", "quantity": 5, "for_query": "hex bolt hd"}]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items, pending=SAME_QUANTITY_PENDING))

    assert [row["status"] for row in message_payload(command)["items"]] == ["invalid_quantity", "unknown_id"]
    assert set(command.update) == {"messages"}  # nothing added, no pending entry cleared


async def test_replace_of_a_listed_id_clears_nothing_even_with_for_query(catalog):
    args = add_args([{"product_id": "P-0002", "quantity": 5, "for_query": "hex bolt hd"}],
                    replace=True, pending=SAME_QUANTITY_PENDING)
    args["state"]["shortlist"] = [line(catalog, "P-0002", 3)]

    command = await run(tools(catalog)["add_to_shortlist"], args)

    assert "pending" not in command.update


async def test_large_batch_with_long_for_query_values_fits(catalog):
    items = [{"product_id": row["id"], "quantity": 1, "for_query": "q" * 3000} for row in catalog.all()]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items, pending=SAME_QUANTITY_PENDING))

    payload = message_payload(command)  # checks the 2,000-character cap
    assert "q" * 100 not in json.dumps(payload)
    assert len(command.update["shortlist"]) == 63


async def test_replace_editing_listed_items_leaves_open_clarifications_alone(catalog):
    # Removing an item or lowering a quantity re-sends the kept items with replace=true: an edit of
    # the list, not an answer to the open "hex bolt" question that also offers P-0002.
    pending = {"hex bolt": {"quantity": 4, "choices": ["P-0002", "P-0003"]}}
    args = add_args([{"product_id": "P-0001", "quantity": 2}, {"product_id": "P-0002", "quantity": 3}],
                    replace=True, pending=pending)
    args["state"]["shortlist"] = [line(catalog, "P-0001", 5), line(catalog, "P-0002", 3)]

    command = await run(tools(catalog)["add_to_shortlist"], args)

    assert "pending" not in command.update
    assert add_shortlist_items(args["state"]["shortlist"], command.update["shortlist"]) == [
        line(catalog, "P-0001", 2), line(catalog, "P-0002", 3)]


async def test_replace_adding_a_new_offered_id_clears_its_clarification(catalog):
    pending = {"hex bolt": {"quantity": 4, "choices": ["P-0002", "P-0003"]}}
    args = add_args([{"product_id": "P-0001", "quantity": 5}, {"product_id": "P-0003", "quantity": 4}],
                    replace=True, pending=pending)
    args["state"]["shortlist"] = [line(catalog, "P-0001", 5)]

    command = await run(tools(catalog)["add_to_shortlist"], args)

    assert command.update["pending"] == {"hex bolt": None}


async def test_add_without_replace_of_a_listed_id_still_answers_a_clarification(catalog):
    # unchanged behaviour: without replace, adding counts as answering, even for a listed id
    pending = {"hex bolt": {"quantity": 4, "choices": ["P-0002", "P-0003"]}}
    args = add_args([{"product_id": "P-0002", "quantity": 4}], pending=pending)
    args["state"]["shortlist"] = [line(catalog, "P-0002", 3)]

    command = await run(tools(catalog)["add_to_shortlist"], args)

    assert command.update["pending"] == {"hex bolt": None}


async def test_duplicate_ids_in_one_batch_sum(catalog):
    items = [{"product_id": "P-0001", "quantity": 5}, {"product_id": "P-0001", "quantity": 3}]
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items))

    assert add_shortlist_items([], command.update["shortlist"]) == [line(catalog, "P-0001", 8)]


async def test_add_null_price_product_keeps_none(catalog):
    command = await run(tools(catalog)["add_to_shortlist"], add_args([{"product_id": "P-0053", "quantity": 2}]))

    (item,) = command.update["shortlist"]
    assert item["unit_price"] is None and item["product_id"] == "P-0053"


async def test_large_batch_fits_and_updates_state_in_full(catalog):
    items = [{"product_id": row["id"], "quantity": 1} for row in catalog.all()]
    items.append({"product_id": "Q" * 3000, "quantity": 1})
    command = await run(tools(catalog)["add_to_shortlist"], add_args(items))

    assert len(command.update["shortlist"]) == 63
    payload = message_payload(command)
    assert payload["truncated"] is True


# ---------------------------------------------------------------- get_shortlist


async def test_get_shortlist_total_with_null_price(catalog):
    shortlist = [line(catalog, "P-0001", 10), line(catalog, "P-0053", 2), line(catalog, "P-0002", 3)]
    message = await run(tools(catalog)["get_shortlist"], {"state": {"shortlist": shortlist, "pending": {}}})

    payload = tool_message_payload(message)
    expected = round(10 * catalog.get("P-0001")["price"] + 3 * catalog.get("P-0002")["price"], 2)
    assert payload["items"] == shortlist
    assert payload["totals"] == {"MYR": expected}
    assert payload["unpriced"] == ["P-0053"]
    assert "P-0053" in payload["note"]


async def test_get_shortlist_empty(catalog):
    message = await run(tools(catalog)["get_shortlist"], {"state": {"shortlist": [], "pending": {}}})

    payload = tool_message_payload(message)
    assert (payload["items"], payload["totals"], payload["unpriced"]) == ([], {}, [])
    assert payload["message"]


async def test_get_shortlist_large_fits_and_total_counts_every_line(catalog):
    shortlist = [line(catalog, row["id"], 2) for row in catalog.all()]
    message = await run(tools(catalog)["get_shortlist"], {"state": {"shortlist": shortlist, "pending": {}}})

    payload = tool_message_payload(message)
    priced = sum(2 * row["price"] for row in catalog.all() if row["price"] is not None)
    assert payload["totals"] == {"MYR": round(priced, 2)}
    assert payload["unpriced"] == ["P-0053", "0090012"]
    assert payload["truncated"] is True


async def test_get_shortlist_never_reads_the_catalog(catalog, monkeypatch):
    get_shortlist = tools(catalog)["get_shortlist"]

    def boom(*args, **kwargs):
        raise AssertionError("get_shortlist read the catalog")

    for name in ("get", "all", "categories", "in_category"):
        monkeypatch.setattr(catalog, name, boom)
    message = await run(get_shortlist, {"state": {"shortlist": [line(Catalog(), "P-0001", 1)], "pending": {}}})
    assert tool_message_payload(message)["items"][0]["product_id"] == "P-0001"


# ---------------------------------------------------------------- what the model sees


def test_model_facing_schemas_hide_injected_arguments(catalog):
    by_name = tools(catalog)
    props = {name: t.tool_call_schema.model_json_schema().get("properties", {}) for name, t in by_name.items()}

    assert set(props) == {"search_products", "get_product_details", "add_to_shortlist", "get_shortlist"}
    assert set(props["search_products"]) == {"query", "quantity", "category"}
    assert set(props["get_product_details"]) == {"product_id"}
    assert set(props["add_to_shortlist"]) == {"items", "replace"}
    assert props["get_shortlist"] == {}
    schema = by_name["add_to_shortlist"].tool_call_schema.model_json_schema()
    item = next(iter(schema["$defs"].values()))
    assert set(item["required"]) == {"product_id", "quantity"}  # told required, tolerated if missing
    assert "description" not in item  # no implementation notes leak into the model's view
    assert item["properties"]["product_id"]["type"] == "string"
    assert set(item["properties"]) == {"product_id", "quantity", "for_query"}  # for_query: optional
    assert item["properties"]["for_query"]["type"] == "string"
    assert "copy the query text inside the quotes from the pending list" in item["properties"]["for_query"]["description"]
    assert all("default" not in field for field in item["properties"].values())
    item_quantity = item["properties"]["quantity"]
    for quantity in (props["search_products"]["quantity"], item_quantity):
        # no numeric bounds: the model must send 0 or 20,000 as given and let the tool report it
        assert quantity["type"] == "integer" and "minimum" not in quantity and "maximum" not in quantity
        assert "1 to 10,000" in quantity["description"]
        # the model passes the user's quantity on; the tool, not the caller, reports a bad one
        assert "exactly as the user gave it" in quantity["description"]
        assert "do not reject it yourself" in quantity["description"]
    # true for search_products too, where only a clarification reports the value
    assert "an invalid value is reported by the tools" in props["search_products"]["quantity"]["description"]
    # a question with a number in it ("do you have 3 in stock?") must not create a pending entry
    assert "Leave it out when the user is not asking to add" in props["search_products"]["quantity"]["description"]
    assert "Pass `quantity` when the user asked to add and said how many" in by_name["search_products"].description
    for each in by_name.values():
        assert each.description and "\n    " not in each.description


# ---------------------------------------------------------------- through the real agent graph


def parallel_calls(*calls: tuple[str, dict, str]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": i} for n, a, i in calls])


async def run_agent(catalog: Catalog, search, first_turn: AIMessage) -> dict:
    model = ScriptedChatModel([first_turn, AIMessage("done")])
    agent = create_agent(model, tools=build_tools(catalog, search), state_schema=CatalogAgentState)
    return await agent.ainvoke({"messages": [HumanMessage("add 5 of A and 3 of B")]})


async def test_parallel_auto_selecting_searches_in_one_turn(catalog):
    search = PickPerQuery({"hex bolt": "P-0001", "gate valve": "P-0061"})
    turn = parallel_calls(
        ("search_products", {"query": "hex bolt", "quantity": 5}, "s1"),
        ("search_products", {"query": "gate valve", "quantity": 3}, "s2"),
    )
    result = await run_agent(catalog, search, turn)

    assert result["selected_product"] == compact_row(catalog.get("P-0061"))  # last call in the turn wins
    statuses = [json.loads(m.content)["status"] for m in result["messages"] if isinstance(m, ToolMessage)]
    assert statuses == ["selected", "selected"]


async def test_parallel_details_calls_in_one_turn(catalog):
    turn = parallel_calls(
        ("get_product_details", {"product_id": "P-0002"}, "d1"),
        ("get_product_details", {"product_id": "P-0001"}, "d2"),
    )
    result = await run_agent(catalog, StubSearch("no_results"), turn)

    assert result["selected_product"] == compact_row(catalog.get("P-0001"))
    notes = [json.loads(m.content).get("note") for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(notes) == 2 and all(notes)


# ---------------------------------------------------------------- category listing

REAL_CATEGORIES = sorted(Catalog().categories())


def category_ids(catalog: Catalog, *names: str) -> list[str]:
    return [row["id"] for name in names for row in catalog.in_category(name)]


def assert_whole_listing(command: Command, catalog: Catalog, *names: str) -> dict:
    payload = message_payload(command)
    assert payload["status"] == "category_listing"
    assert payload["categories"] == list(names)
    assert [choice["id"] for choice in payload["choices"]] == category_ids(catalog, *names)  # all, and only those
    assert payload["count"] == len(payload["choices"])
    assert "truncated" not in payload and "omitted_items" not in payload and "category_note" not in payload
    assert "Show every one" in payload["note"] and "add none and leave none out" in payload["note"]
    assert set(command.update) == {"messages"}  # browsing selects nothing and leaves pending alone
    return payload


@pytest.mark.parametrize("name", REAL_CATEGORIES)
async def test_a_category_request_lists_every_product_of_that_category_and_no_other(catalog, name):
    # the live replies showed five ranked products, some from other categories: a category is now listed, not ranked
    for args in (
        {"query": name, "category": name},
        {"query": name},
        {"query": f"show me the {name.lower()}"},
        {"query": f"what {name.upper()} do you have?"},
        {"query": "show me everything", "category": f" {name.lower()} "},
        {"query": "", "category": name},
        {"query": name, "category": "no such category"},
    ):
        stub = StubSearch("needs_clarification", [("P-0001", 0.5), ("P-0041", 0.4)])
        payload = assert_whole_listing(await run(tools(catalog, stub)["search_products"], args), catalog, name)
        assert stub.calls == [], args  # not ranked at all
        for choice in payload["choices"]:
            assert choice == choice_row(catalog.get(choice["id"]))
            assert catalog.get(choice["id"])["category"] == name


async def test_and_is_read_as_the_ampersand_of_a_category_name(catalog):
    stub = StubSearch("no_results")
    command = await run(tools(catalog, stub)["search_products"], {"query": "everything in cables and wiring"})

    assert_whole_listing(command, catalog, "Cables & Wiring")
    assert len(message_payload(command)["choices"]) == 13


@pytest.mark.parametrize(("query", "names"), [
    ("cables", ["Cables & Wiring"]),
    ("safety", ["Safety Equipment"]),
    ("electrical", ["Electrical"]),  # not Electricals: whole words only
    ("electricals", ["Electricals"]),
    ("show me all the tools", ["Hand Tools", "Power Tools"]),
])
async def test_a_word_of_a_category_name_lists_each_category_it_names(catalog, query, names):
    stub = StubSearch("no_results")
    payload = assert_whole_listing(await run(tools(catalog, stub)["search_products"], {"query": query}), catalog, *names)

    assert stub.calls == []
    if len(names) > 1:  # each row says which category it is in
        assert [choice["category"] for choice in payload["choices"]] == [
            catalog.get(choice["id"])["category"] for choice in payload["choices"]]
    else:
        assert all("category" not in choice for choice in payload["choices"])


@pytest.mark.parametrize("args", [
    {"query": "hex bolt"},
    {"query": "cable"},  # a product word, not the category word "cables"
    {"query": "pvc cables"},  # names a kind of product inside the category
    {"query": "drill", "category": "Power Tools"},
    {"query": "fasteners", "quantity": 5},  # adding: the user picks one and the quantity is remembered
    {"query": "fasteners", "quantity": 0},
    {"query": "show me everything"},
    {"query": "!!!"},
], ids=lambda args: json.dumps(args))
async def test_other_requests_are_still_ranked(catalog, args):
    stub = StubSearch("needs_clarification", [("P-0001", 0.5), ("P-0041", 0.4)])
    payload = message_payload(await run(tools(catalog, stub)["search_products"], args))

    assert payload["status"] == "needs_clarification" and len(stub.calls) == 1
    assert stub.calls[0][:2] == (args["query"], args.get("category"))


# ---------------------------------------------------------------- get_product_details: "how many?"


def offered(*product_ids: str, status: str = "needs_clarification") -> ToolMessage:
    choices = [{"id": product_id, "name": "x"} for product_id in product_ids]
    return ToolMessage(content=json.dumps({"status": status, "choices": choices}), tool_call_id="s-1")


def details_after(product_id: str, messages: list, shortlist: list | None = None, pending: dict | None = None) -> dict:
    return {"product_id": product_id,
            "state": {"shortlist": shortlist or [], "pending": pending or {}, "messages": messages}}


@pytest.mark.parametrize("status", ["needs_clarification", "category_listing"])
@pytest.mark.parametrize("said", ["I choose P-0025", 'I choose P-0025 for "mcb"', "the second one", "what is P-0025"])
async def test_details_of_a_product_from_the_choices_shown_ask_how_many(catalog, status, said):
    # the user picked one of the choices and no quantity was given: the reply ends by asking for it
    messages = [HumanMessage("mcb"), offered("P-0023", "P-0025", status=status), AIMessage("Which one?"), HumanMessage(said)]
    command = await run(tools(catalog)["get_product_details"], details_after("P-0025", messages))

    payload = message_payload(command)
    assert payload["question"] == HOW_MANY == "How many would you like to add to your shortlist?"
    assert payload["note"].startswith("No quantity is pending for this product.")
    assert "end the reply with the question below" in payload["note"]
    assert "call add_to_shortlist with P-0025 and that number" in payload["note"]
    assert "for_query" not in payload["note"] and "remembered" not in payload["note"]
    assert {k: v for k, v in payload.items() if k not in ("note", "question")} == catalog.get("P-0025")
    assert command.update["selected_product"] == compact_row(catalog.get("P-0025"))


@pytest.mark.parametrize("messages", [
    [HumanMessage("what is P-0025")],
    [HumanMessage("mcb"), offered("P-0023", "P-0024"), HumanMessage("what is P-0025")],  # shown, but not this one
    [HumanMessage("x"), ToolMessage(content="not json", tool_call_id="s-1"),
     ToolMessage(content=json.dumps({"choices": "P-0025"}), tool_call_id="s-2"),
     ToolMessage(content=json.dumps(["P-0025"]), tool_call_id="s-3"), HumanMessage("what is P-0025")],
], ids=["typed-id", "another-choice-list", "malformed-tool-results"])
async def test_details_of_a_product_that_was_not_offered_ask_nothing(catalog, messages):
    payload = message_payload(await run(tools(catalog)["get_product_details"], details_after("P-0025", messages)))

    assert "question" not in payload
    assert_not_pending_note(payload["note"])


async def test_details_of_a_product_already_on_the_shortlist_ask_nothing(catalog):
    messages = [HumanMessage("mcb"), offered("P-0023", "P-0025"), HumanMessage("what is P-0025")]
    payload = message_payload(await run(tools(catalog)["get_product_details"],
                                        details_after("P-0025", messages, shortlist=[line(catalog, "P-0025", 2)])))

    assert "question" not in payload
    assert_not_pending_note(payload["note"])


async def test_a_remembered_quantity_wins_over_the_how_many_question(catalog):
    messages = [HumanMessage("add 2 mcb"), offered("P-0023", "P-0025"), HumanMessage("I choose P-0025")]
    pending = {"mcb": {"quantity": 2, "choices": ["P-0023", "P-0025"]}}
    payload = message_payload(await run(tools(catalog)["get_product_details"],
                                        details_after("P-0025", messages, pending=pending)))

    assert "question" not in payload
    assert_pending_note(payload["note"], "P-0025", 2, "mcb")


async def test_every_offered_product_keeps_the_question_within_the_cap(catalog):
    get_product_details = tools(catalog)["get_product_details"]
    for row in catalog.all():
        messages = [offered(row["id"]), HumanMessage(f"I choose {row['id']}")]
        payload = message_payload(await run(get_product_details, details_after(row["id"], messages)))
        assert payload["question"] == HOW_MANY and "end the reply with the question below" in payload["note"]
