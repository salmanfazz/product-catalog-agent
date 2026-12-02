"""Pure helpers for the Streamlit UI (`app.py`): no Streamlit import, no I/O.

`choices_from_tool_message` reads the clarification choices out of a `search_products` result;
`shortlist_rows` and `shortlist_totals_text` format the agent's shortlist state for the side panel.
The totals come from `shortlist_totals`, the same function `get_shortlist` uses.
"""
from __future__ import annotations

import json
from typing import Any

from agent_app.state import shortlist_totals

UNAVAILABLE = "unavailable"
EMPTY_SHORTLIST = "Shortlist is empty"


def choices_from_tool_message(content: str) -> list[dict]:
    """The choices of a "needs_clarification" result; `[]` for anything else, never an exception."""
    if not isinstance(content, str):
        return []
    try:
        payload = json.loads(content)
    except ValueError:
        return []
    if not isinstance(payload, dict) or payload.get("status") != "needs_clarification":
        return []
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return []
    return [choice for choice in choices if isinstance(choice, dict) and isinstance(choice.get("id"), str)]


def choice_label(choice: dict) -> str:
    """Button text for one choice: id, name and price (the choice rows carry no currency)."""
    price = choice.get("price")
    if isinstance(price, (int, float)) and not isinstance(price, bool):
        unit = f" per {choice['uom']}" if choice.get("uom") else ""
        price_text = f"{price:.2f}{unit}"
    else:
        price_text = "price unavailable"
    return f"{choice['id']}: {choice.get('name', '')}, {price_text}"


def _money(amount: float, currency: str) -> str:
    return f"{amount:.2f} {currency}"


def _lines(state: dict) -> list[dict[str, Any]]:
    return list(state.get("shortlist") or [])


def shortlist_rows(state: dict) -> list[dict]:
    """One row per shortlist line: id, name, quantity, unit price and line total (as text)."""
    rows = []
    for line in _lines(state):
        line_totals, _ = shortlist_totals([line])
        if line_totals:
            (currency, total), = line_totals.items()
            unit_price, line_total = _money(line["unit_price"], currency), _money(total, currency)
        else:
            unit_price = line_total = UNAVAILABLE
        rows.append({"id": line["product_id"], "name": line["name"], "quantity": line["quantity"],
                     "unit price": unit_price, "line total": line_total})
    return rows


def shortlist_totals_text(state: dict) -> str:
    """'Total: 5.55 MYR', one amount per currency, saying how many items have no price."""
    lines = _lines(state)
    if not lines:
        return EMPTY_SHORTLIST
    totals, unpriced = shortlist_totals(lines)
    text = "Total: " + (", ".join(_money(value, key) for key, value in totals.items()) or "no priced items")
    if len(unpriced) == 1:
        text += ". 1 item has no price and is not included."
    elif unpriced:
        text += f". {len(unpriced)} items have no price and are not included."
    return text
