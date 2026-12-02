"""AgentState and its reducers: add_shortlist_items (merge by id, sum quantities, replace signal),
merge_pending, and keep_last_selected (last write wins); shortlist_totals, the per-currency totals
that get_shortlist and the UI share."""

from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain.agents import AgentState


class ShortlistItem(TypedDict):
    product_id: str
    name: str
    quantity: int
    unit_price: float | None
    currency: str | None


@dataclass
class Replace:
    """Reducer signal: discard the current shortlist and start from `items`.

    Module-level so the checkpointer can restore it by its import path.
    """

    items: list[ShortlistItem] = field(default_factory=list)


def _merge_items(
    base: list[ShortlistItem], items: list[ShortlistItem]
) -> list[ShortlistItem]:
    """Merge `items` into copies of `base` by product_id; return a new list of new dicts."""
    merged = [dict(line) for line in base]
    position = {line["product_id"]: index for index, line in enumerate(merged)}
    for incoming in items:
        index = position.get(incoming["product_id"])
        if index is None:
            position[incoming["product_id"]] = len(merged)
            merged.append(dict(incoming))
            continue
        line = merged[index]
        line["quantity"] += incoming["quantity"]
        if line.get("unit_price") is None:
            line["unit_price"] = incoming.get("unit_price")
        if line.get("currency") is None:
            line["currency"] = incoming.get("currency")
    return merged


def add_shortlist_items(
    existing: list[ShortlistItem] | None,
    update: list[ShortlistItem] | Replace | None,
) -> list[ShortlistItem]:
    if isinstance(update, Replace):
        return _merge_items([], update.items)
    return _merge_items(existing or [], update or [])


def shortlist_totals(lines: list[ShortlistItem]) -> tuple[dict[str, float], list[str]]:
    """The total per currency over the priced lines (summed, then rounded to 2 places), and the
    ids of the lines with no price. A priced line with no currency counts under "unknown".

    Shared by the `get_shortlist` tool and the UI's shortlist panel.
    """
    totals: dict[str, float] = {}
    unpriced = []
    for line in lines:
        if line.get("unit_price") is None:
            unpriced.append(line["product_id"])
            continue
        currency = line.get("currency") or "unknown"
        totals[currency] = totals.get(currency, 0.0) + line["quantity"] * line["unit_price"]
    return {key: round(value, 2) for key, value in totals.items()}, unpriced


def merge_pending(
    existing: dict[str, dict] | None,
    update: dict[str, dict | None] | None,
) -> dict[str, dict]:
    merged = dict(existing or {})
    for key, value in (update or {}).items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def keep_last_selected(existing: dict | None, update: dict | None) -> dict | None:
    """Last write wins, so parallel tool calls in one step may each select a product.

    LangGraph applies one step's writes in tool-call order, so the last call in the turn wins.
    A `None` write reaches this reducer as `update=None` and clears the field.
    """
    return update


class CatalogAgentState(AgentState):
    selected_product: Annotated[dict | None, keep_last_selected]
    shortlist: Annotated[list[ShortlistItem], add_shortlist_items]
    pending: Annotated[dict[str, dict], merge_pending]
