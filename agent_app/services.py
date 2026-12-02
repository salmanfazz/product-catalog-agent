"""Safe access to the catalog rows, and fitting tool results to the 2,000-character cap.

`CatalogService` (the starter kit) hands out its internal dicts and ignores the `category`
argument of `search()`, and it must not be edited. `Catalog` wraps it so callers only ever
see copies, and does its own category filtering. `fit` is the single place that guarantees
every tool result the agent sees is at most `MAX_TOOL_CHARS` characters of JSON.
"""
from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from typing import Any

from catalog import CatalogService

MAX_TOOL_CHARS = 2000

_ELLIPSIS = "..."
_STRING_FLOOR = 24  # first pass keeps at least this many chars of any string (ids, short names)
_HARD_FLOOR = len(_ELLIPSIS)
_PROTECTED_LIST_KEY = "choices"

_COMPACT_KEYS = ("id", "code", "name", "category", "description", "price", "currency", "uom", "stock")
_CHOICE_KEYS = ("id", "code", "name", "price", "currency", "uom")


class Catalog:
    """Copy-returning, correctly filtering view over a `CatalogService`."""

    def __init__(self, service: CatalogService | None = None) -> None:
        self._service = service if service is not None else CatalogService()

    def get(self, product_id: str) -> dict:
        """A copy of the row; raises `catalog.ProductNotFound` for an unknown id."""
        return copy.deepcopy(self._service.get_product(product_id))

    def all(self) -> list[dict]:
        return copy.deepcopy(self._service.all_products())

    def categories(self) -> list[str]:
        return list(self._service.list_categories())

    def in_category(self, category: str) -> list[dict]:
        """Rows whose category equals `category` ignoring case and surrounding whitespace.

        Exact otherwise: `Electrical` and `Electricals` are different categories.
        """
        wanted = category.strip().casefold()
        return [row for row in self.all() if str(row.get("category", "")).strip().casefold() == wanted]


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(limit - len(_ELLIPSIS), 0)] + _ELLIPSIS


def compact_row(row: dict, max_description: int = 200) -> dict:
    out = {key: row[key] for key in _COMPACT_KEYS if key in row}
    if isinstance(out.get("description"), str):
        out["description"] = _truncate(out["description"], max_description)
    return out


def choice_row(row: dict) -> dict:
    return {key: row[key] for key in _CHOICE_KEYS if key in row}


# ---------------------------------------------------------------- fit


def _size(value: Any) -> int:
    return len(json.dumps(value))


def _string_slots(node: Any) -> Iterator[tuple[Any, Any, str | None]]:
    """Yield (container, key_or_index, dict_key_name) for every string value in `node`."""
    if isinstance(node, dict):
        pairs = list(node.items())
    elif isinstance(node, list):
        pairs = list(enumerate(node))
    else:
        return
    for key, value in pairs:
        if isinstance(value, str):
            yield node, key, key if isinstance(node, dict) else None
        else:
            yield from _string_slots(value)


def _trimmable_lists(node: Any) -> Iterator[list]:
    """Yield every non-empty list that may lose items (never the one under "choices")."""
    if isinstance(node, dict):
        children = [(key, value) for key, value in node.items()]
    elif isinstance(node, list):
        children = [(None, value) for value in node]
    else:
        return
    for key, value in children:
        if isinstance(value, list) and value and key != _PROTECTED_LIST_KEY:
            yield value
        yield from _trimmable_lists(value)


def _cost(text: str) -> int:
    """JSON characters `text` takes up inside the quotes (non-ASCII costs 6 each when escaped)."""
    return len(json.dumps(text)) - 2


def _cut(text: str, target: int) -> str:
    """Longest prefix of `text` plus "..." whose JSON cost is at most `target` (>= 3)."""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if _cost(text[:mid] + _ELLIPSIS) <= target:
            low = mid
        else:
            high = mid - 1
    return text[:low] + _ELLIPSIS


def _next_length(longest: int, runner_up: int, tied: int, excess: int, floor: int) -> int:
    """New JSON cost for the longest string(s): level down towards the runner-up, not below `floor`.

    All strings tied for longest are cut together, so every row stays equally readable instead
    of one being wiped out. `excess` is shared among them when they are tied.
    Always strictly below `longest` as long as `longest > floor`, so loops terminate.
    """
    return max(floor, longest - -(-excess // tied), runner_up)


def _shrink_strings(work: dict, max_chars: int, floor: int, only_description: bool) -> None:
    """Repeatedly cut the longest eligible string until the result fits or none can shrink.

    Lengths are JSON costs, not code points, so escaped characters are not over-cut.
    """
    while (excess := _size(work) - max_chars) > 0:
        slots = [
            (container, key, _cost(container[key]))
            for container, key, name in _string_slots(work)
            if name == "description" or not only_description
        ]
        slots = [slot for slot in slots if slot[2] > floor]
        if not slots:
            return
        costs = sorted((cost for _, _, cost in slots), reverse=True)
        longest = costs[0]
        tied = costs.count(longest)
        runner_up = costs[tied] if tied < len(costs) else 0
        target = _next_length(longest, runner_up, tied, excess, floor)
        for container, key, cost in slots:
            if cost == longest:
                container[key] = _cut(container[key], target)


def _trim_lists(work: dict, max_chars: int) -> None:
    """Drop trailing items from the longest list until the result fits or none is left."""
    omitted = 0
    while _size(work) > max_chars:
        lists = list(_trimmable_lists(work))
        if not lists:
            return
        max(lists, key=len).pop()
        omitted += 1
        work["omitted_items"] = omitted


def fit(result: dict, max_chars: int = MAX_TOOL_CHARS) -> dict:
    """Return `result` (never mutated) as a dict whose `json.dumps` is at most `max_chars`.

    Shrink order, re-measuring after every step: `description` strings anywhere (down to "..."),
    then the longest other strings (down to a 24-character floor, so ids and short names stay
    legible), then trailing items of the longest list not under a "choices" key (counted in
    top-level `omitted_items`; "choices" never loses items), then any string down to "...".
    If that still cannot fit, returns `{"truncated": True, "error": "result too large to return"}`.
    Lengths are measured as JSON characters, so escaped non-ASCII text is trimmed, not wiped.
    Anything changed sets top-level `"truncated": True`. A result that already fits comes back
    with equal content and no `truncated` key.
    """
    if _size(result) <= max_chars:
        return copy.deepcopy(result)

    work = json.loads(json.dumps(result))  # private, JSON-normalised copy
    work["truncated"] = True
    _shrink_strings(work, max_chars, _HARD_FLOOR, only_description=True)
    _shrink_strings(work, max_chars, _STRING_FLOOR, only_description=False)
    _trim_lists(work, max_chars)
    _shrink_strings(work, max_chars, _HARD_FLOOR, only_description=False)
    if _size(work) > max_chars:
        return {"truncated": True, "error": "result too large to return"}
    return work
