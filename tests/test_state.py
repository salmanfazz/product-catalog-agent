"""State schema and reducers: add_shortlist_items, merge_pending, Replace."""

import copy
from typing import Annotated, get_type_hints

from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import InjectedToolCallId, tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent_app.state import (
    CatalogAgentState,
    Replace,
    add_shortlist_items,
    keep_last_selected,
    merge_pending,
)
from tests.scripted_model import ScriptedChatModel


def item(product_id, quantity=1, name=None, unit_price=10.0, currency="USD"):
    return {
        "product_id": product_id,
        "name": name or f"Product {product_id}",
        "quantity": quantity,
        "unit_price": unit_price,
        "currency": currency,
    }


def test_adds_new_item_to_none():
    a = item("A", 2)

    assert add_shortlist_items(None, [a]) == [a]


def test_none_or_empty_update_keeps_existing_content():
    existing = [item("A", 2)]

    assert add_shortlist_items(existing, None) == existing
    assert add_shortlist_items(existing, []) == existing
    assert add_shortlist_items(None, None) == []
    assert add_shortlist_items(None, []) == []


def test_same_id_sums_quantities():
    result = add_shortlist_items([item("A", 5)], [item("A", 2)])

    assert result == [item("A", 7)]


def test_same_id_keeps_existing_name_and_fills_missing_price_and_currency():
    existing = [item("A", 1, name="Old name", unit_price=None, currency=None)]
    update = [item("A", 2, name="New name", unit_price=9.5, currency="EUR")]

    assert add_shortlist_items(existing, update) == [
        item("A", 3, name="Old name", unit_price=9.5, currency="EUR")
    ]


def test_same_id_does_not_overwrite_existing_price_and_currency():
    existing = [item("A", 1, unit_price=10.0, currency="USD")]
    update = [item("A", 2, unit_price=99.0, currency="EUR")]

    assert add_shortlist_items(existing, update) == [item("A", 3, unit_price=10.0, currency="USD")]


def test_batch_with_duplicate_ids_in_one_update():
    result = add_shortlist_items(None, [item("A", 5), item("B", 3), item("A", 2)])

    assert result == [item("A", 7), item("B", 3)]


def test_preserves_insertion_order():
    existing = [item("B", 1), item("A", 1)]
    update = [item("C", 1), item("A", 4), item("D", 1), item("B", 2)]

    result = add_shortlist_items(existing, update)

    assert [(i["product_id"], i["quantity"]) for i in result] == [
        ("B", 3),
        ("A", 5),
        ("C", 1),
        ("D", 1),
    ]


def test_replace_clears_and_resets():
    x = item("X", 3)

    assert add_shortlist_items([item("A", 1)], Replace([x])) == [x]
    assert add_shortlist_items([item("A", 1)], Replace()) == []
    assert add_shortlist_items(None, Replace()) == []


def test_replace_sums_duplicates_inside_replace():
    result = add_shortlist_items([item("A", 9)], Replace([item("B", 1), item("B", 2)]))

    assert result == [item("B", 3)]


def test_replace_wins_over_existing_and_later_adds_still_merge():
    existing = [item("A", 5), item("B", 1)]

    after_replace = add_shortlist_items(existing, Replace([item("C", 2)]))
    assert after_replace == [item("C", 2)]

    after_add = add_shortlist_items(after_replace, [item("C", 3), item("A", 1)])
    assert after_add == [item("C", 5), item("A", 1)]


def test_does_not_mutate_inputs():
    existing = [item("A", 5), item("B", 1)]
    update = [item("A", 2), item("C", 4), item("C", 1)]
    replace = Replace([item("A", 2), item("A", 3)])
    existing_before = copy.deepcopy(existing)
    update_before = copy.deepcopy(update)
    replace_before = copy.deepcopy(replace)

    merged = add_shortlist_items(existing, update)
    replaced = add_shortlist_items(existing, replace)

    assert existing == existing_before
    assert update == update_before
    assert replace == replace_before
    # Results are new lists holding new dicts, never the caller's dicts.
    for result in (merged, replaced):
        assert result is not existing and result is not update
        assert all(r is not src for r in result for src in existing + update + replace.items)
    # Mutating a result must not leak into the inputs.
    merged[0]["quantity"] = 999
    replaced[0]["quantity"] = 999
    assert existing == existing_before
    assert replace == replace_before


def test_none_update_returns_new_list_with_new_dicts():
    existing = [item("A", 1)]

    result = add_shortlist_items(existing, None)

    assert result == existing
    assert result is not existing and result[0] is not existing[0]


def test_merge_pending_adds_and_deletes_key():
    a = {"product_id": "A", "quantity": 1}
    b = {"product_id": "B", "quantity": 2}

    added = merge_pending(None, {"A": a, "B": b})
    assert added == {"A": a, "B": b}

    deleted = merge_pending(added, {"A": None, "missing": None})
    assert deleted == {"B": b}

    overwritten = merge_pending(deleted, {"B": {"product_id": "B", "quantity": 7}})
    assert overwritten == {"B": {"product_id": "B", "quantity": 7}}


def test_merge_pending_none_update_returns_copy_and_does_not_mutate():
    existing = {"A": {"quantity": 1}}
    update = {"B": {"quantity": 2}, "A": None}
    existing_before = copy.deepcopy(existing)
    update_before = copy.deepcopy(update)

    assert merge_pending(existing, None) == existing
    assert merge_pending(existing, None) is not existing
    assert merge_pending(None, None) == {}

    merge_pending(existing, update)
    assert existing == existing_before
    assert update == update_before


def test_keep_last_selected_takes_the_latest_write_and_none_clears():
    first, second = {"id": "P-0001"}, {"id": "P-0002"}
    assert keep_last_selected(None, first) is first
    assert keep_last_selected(first, second) is second
    assert keep_last_selected(second, None) is None


def test_selected_product_has_a_reducer():
    hint = get_type_hints(CatalogAgentState, include_extras=True)["selected_product"]
    assert keep_last_selected in hint.__metadata__


def test_state_schema_declares_expected_fields():
    assert {"messages", "selected_product", "shortlist", "pending"} <= set(
        CatalogAgentState.__annotations__
    )


async def test_replace_signal_survives_checkpointer_through_real_state():
    @tool
    async def add_items(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Add two lines to the shortlist."""
        return Command(
            update={
                "shortlist": [item("A", 2), item("B", 1)],
                "messages": [ToolMessage(content="added", tool_call_id=tool_call_id)],
            }
        )

    @tool
    async def replace_items(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Replace the shortlist with one line."""
        return Command(
            update={
                "shortlist": Replace([item("C", 4)]),
                "messages": [ToolMessage(content="replaced", tool_call_id=tool_call_id)],
            }
        )

    model = ScriptedChatModel(
        [
            AIMessage(content="", tool_calls=[{"name": "add_items", "args": {}, "id": "t1"}]),
            AIMessage("added"),
            AIMessage(content="", tool_calls=[{"name": "replace_items", "args": {}, "id": "t2"}]),
            AIMessage("replaced"),
        ]
    )
    agent = create_agent(
        model,
        tools=[add_items, replace_items],
        state_schema=CatalogAgentState,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "shortlist-thread"}}

    await agent.ainvoke({"messages": [HumanMessage("add")]}, config)
    first = (await agent.aget_state(config)).values["shortlist"]
    assert first == [item("A", 2), item("B", 1)]

    await agent.ainvoke({"messages": [HumanMessage("replace")]}, config)
    final = (await agent.aget_state(config)).values["shortlist"]

    assert final == [item("C", 4)]
    assert type(final) is list
    assert all(type(line) is dict for line in final)
