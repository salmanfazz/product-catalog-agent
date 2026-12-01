"""The four tools: search_products, get_product_details, add_to_shortlist, get_shortlist.

Every payload the model reads goes through `fit` (the 2,000-character cap). Tools that change
state return a `Command` carrying their own ToolMessage (built by `_message`); the read-only
`get_shortlist` returns a dict.
"""
from __future__ import annotations

import asyncio
import inspect
import json
from collections import Counter
from typing import Annotated, Any

from langchain.messages import ToolMessage
from langchain.tools import BaseTool, InjectedState, InjectedToolCallId, tool
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema

from agent_app.search import HybridSearch
from agent_app.services import Catalog, choice_row, compact_row, fit
from agent_app.state import Replace, ShortlistItem
from catalog import ProductNotFound

MAX_QUANTITY = 10_000
MAX_CHOICES = 5

# Quantities are typed `Any` so that "5", 2.5, True, 0 reach `valid_quantity` unchanged and come
# back as a per-item status (a plain `int` would coerce "5" -> 5 and True -> 1, and reject 2.5 for
# the whole call). The model is still shown an integer from 1 to 10,000.
Quantity = Annotated[
    Any,
    WithJsonSchema({"type": "integer", "minimum": 1, "maximum": MAX_QUANTITY}),
    Field(description="Number of units: a whole number from 1 to 10,000."),
]

_UNKNOWN_ID = "unknown_id: no product has that id; use search_products to find it."
_BAD_QUANTITY = "invalid_quantity: quantity must be a whole number from 1 to 10,000."
_QUANTITY_NOT_REMEMBERED = (
    "The quantity given was not remembered: it must be a whole number from 1 to 10,000. "
    "Ask for it again after the user picks."
)


def valid_quantity(value: Any) -> bool:
    """A real int (bool is rejected) from 1 to 10,000."""
    return type(value) is int and 1 <= value <= MAX_QUANTITY


def _show_both_as_required(schema: dict) -> None:
    schema["required"] = ["product_id", "quantity"]
    for field in schema["properties"].values():
        field.pop("default", None)


# One requested line. Both fields default to None so that an incomplete item gets its own status
# instead of failing the whole call; the model is still shown both as required. (A docstring here
# would be sent to the model as the item's description.)
class ShortlistRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra=_show_both_as_required)

    product_id: Annotated[
        Any, WithJsonSchema({"type": "string"}), Field(description="Required. Catalog product id, e.g. P-0001.")
    ] = None
    quantity: Annotated[
        Quantity, Field(description="Required. Number of units: a whole number from 1 to 10,000.")
    ] = None


def _lookup(catalog: Catalog, product_id: Any) -> dict | None:
    """The catalog row for `product_id`, or None when it is not a known id string."""
    if not isinstance(product_id, str):
        return None
    try:
        return catalog.get(product_id.strip())
    except ProductNotFound:
        return None


def _message(payload: dict, tool_call_id: str) -> ToolMessage:
    """The one place a payload becomes the capped text the model reads."""
    return ToolMessage(content=json.dumps(fit(payload)), tool_call_id=tool_call_id)


def _score(value: float) -> float:
    return round(float(value), 2)


def _add_summary(results: list[dict], added: int, replace: bool) -> str:
    if not results:
        return "Shortlist cleared." if replace else "No items given; the shortlist is unchanged."
    if added == 0:
        text = "Nothing was added; the shortlist is unchanged."
    elif replace:
        text = f"Shortlist replaced with {added} of {len(results)} items."
    else:
        text = f"Added {added} of {len(results)} items."
    statuses = {row["status"] for row in results}
    if "unknown_id" in statuses:
        text += " " + _UNKNOWN_ID
    if "invalid_quantity" in statuses:
        text += " " + _BAD_QUANTITY
    return text


def build_tools(catalog: Catalog, search: HybridSearch) -> list[BaseTool]:
    counts = Counter(str(row.get("category")) for row in catalog.all())
    suggestions = sorted(counts, key=lambda name: (-counts[name], name))[:MAX_CHOICES]

    @tool
    async def search_products(
        query: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        quantity: Quantity = None,
        category: str | None = None,
    ) -> Command:
        """Find products by name, code or description; optionally only in one category.

        Pass `quantity` when the user said how many, so it is remembered while they choose.
        Returns JSON with "status": "selected" (one confident match in "product", now the
        selected product), "needs_clarification" (up to 5 "choices" to show the user; after they
        pick one, call get_product_details for the picked id, then add_to_shortlist with the
        remembered quantity if one is pending) or "no_results" (with category "suggestions").
        Scores and "confidence" are 0..1.
        """
        decision = await asyncio.to_thread(search.decide, query, category)
        hits = decision.hits[:MAX_CHOICES]
        update: dict[str, Any] = {}
        if decision.status == "no_results" or not hits:
            where = f" in category '{category}'" if category else ""
            payload = {
                "status": "no_results",
                "message": f"No products matched '{query}'{where}. Try other words or a product code, "
                "or browse one of these categories.",
                "suggestions": suggestions,
            }
        elif decision.status == "selected":
            row = compact_row(catalog.get(hits[0].id))
            update["selected_product"] = row
            update["pending"] = {query: None}  # always: deleting an absent key is a no-op
            payload = {"status": "selected", "confidence": _score(hits[0].score), "product": {**row, "score": _score(hits[0].score)}}
        else:
            payload = {
                "status": "needs_clarification",
                "confidence": _score(hits[0].score),
                "question": "Which one did you mean?",
                "choices": [{**choice_row(catalog.get(hit.id)), "score": _score(hit.score)} for hit in hits],
            }
            if valid_quantity(quantity):
                update["pending"] = {query: {"quantity": quantity, "choices": [hit.id for hit in hits]}}
            elif quantity is not None:
                payload["quantity_note"] = _QUANTITY_NOT_REMEMBERED
        update["messages"] = [_message(payload, tool_call_id)]
        return Command(update=update)

    @tool
    def get_product_details(product_id: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Full details for one product id (e.g. P-0001): price, currency, stock, unit and description.

        Makes it the selected product. An unknown id returns "status": "not_found".
        """
        row = _lookup(catalog, product_id)
        if row is None:
            payload = {
                "status": "not_found",
                "message": f"No product has id '{product_id}'. Use search_products to find it by name or code.",
            }
            return Command(update={"messages": [_message(payload, tool_call_id)]})
        return Command(update={"selected_product": compact_row(row), "messages": [_message(row, tool_call_id)]})

    @tool
    def add_to_shortlist(
        items: list[ShortlistRequest],
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict, InjectedState],
        replace: bool = False,
    ) -> Command:
        """Add one or more products to the shortlist in one call; adding a listed id sums quantities.

        `items`: [{"product_id": "P-0001", "quantity": 5}, ...]. `replace=true` swaps the whole
        shortlist for the valid items (with `items=[]` it clears it). Returns every item's status in
        the order given: "added", "invalid_quantity" or "unknown_id"; only added items change the
        shortlist, and if none is valid the shortlist is left as it was.
        """
        results, added = [], []
        for item in items:  # the id is checked before the quantity
            result = {"product_id": item.product_id, "quantity": item.quantity}
            row = _lookup(catalog, item.product_id)
            if row is None:
                results.append({**result, "status": "unknown_id"})
                continue
            if not valid_quantity(item.quantity):
                results.append({**result, "status": "invalid_quantity"})
                continue
            added.append(ShortlistItem(product_id=row["id"], name=row["name"], quantity=item.quantity,
                                       unit_price=row.get("price"), currency=row.get("currency")))
            results.append({**result, "status": "added"})

        update: dict[str, Any] = {}
        if added or (replace and not items):
            update["shortlist"] = Replace(added) if replace else added
        added_ids = {line["product_id"] for line in added}
        stale = {key: None for key, entry in (state.get("pending") or {}).items()
                 if added_ids.intersection(entry.get("choices") or [])}
        if stale:
            update["pending"] = stale
        payload = {"items": results, "message": _add_summary(results, len(added), replace)}
        update["messages"] = [_message(payload, tool_call_id)]
        return Command(update=update)

    @tool
    def get_shortlist(state: Annotated[dict, InjectedState]) -> dict:
        """Show the shortlist: its items (id, name, quantity, unit price, currency) and the total per currency.

        Items with no price are listed under "unpriced" and left out of the totals.
        """
        lines = list(state.get("shortlist") or [])
        if not lines:
            return {"items": [], "totals": {}, "unpriced": [], "message": "The shortlist is empty."}
        totals: dict[str, float] = {}
        unpriced = []
        for line in lines:
            if line.get("unit_price") is None:
                unpriced.append(line["product_id"])
                continue
            currency = line.get("currency") or "unknown"
            totals[currency] = totals.get(currency, 0.0) + line["quantity"] * line["unit_price"]
        payload = {"items": lines, "totals": {key: round(value, 2) for key, value in totals.items()}, "unpriced": unpriced}
        if unpriced:
            payload["note"] = f"No price for {', '.join(unpriced)}; not included in the totals."
        return fit(payload)

    tools = [search_products, get_product_details, add_to_shortlist, get_shortlist]
    for each in tools:  # the model is sent `description` as written: drop docstring indentation
        each.description = inspect.cleandoc(each.description)
    return tools
