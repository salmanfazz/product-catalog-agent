"""AgentState and the add_shortlist_items reducer (merge by id, sum quantities, replace signal)."""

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


class CatalogAgentState(AgentState):
    selected_product: dict | None
    shortlist: Annotated[list[ShortlistItem], add_shortlist_items]
    pending: Annotated[dict[str, dict], merge_pending]
