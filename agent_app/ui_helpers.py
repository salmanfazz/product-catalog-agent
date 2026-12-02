"""Pure helpers for the Streamlit UI (`app.py`): no Streamlit import, no I/O.

`choices_from_tool_message` reads the clarification choices out of a `search_products` result,
`clarification_groups` collects them (with the query each answers) for every clarification in a
turn, and `choice_message` is the text a click on a choice sends;
`shortlist_rows` and `shortlist_totals_text` format the agent's shortlist state for the side panel;
`catalog_rows` and `catalog_categories` build the read-only catalog browser;
`reply_markdown` prepares a chat message for display.
The totals come from `shortlist_totals`, the same function `get_shortlist` uses.
"""
from __future__ import annotations

import json
from typing import Any

from agent_app.state import shortlist_totals

UNAVAILABLE = "unavailable"
EMPTY_SHORTLIST = "Shortlist is empty"
ALL_CATEGORIES = "All categories"


def reply_markdown(text: str) -> str:
    """`text` ready for a markdown widget: every line break is kept and "$" is shown literally.

    Markdown joins lines separated by a single line break, so a reply that puts one category per
    line without bullet marks would be shown as one run of text; two trailing spaces keep the break.
    A "$" would otherwise start a formula.
    """
    return text.replace("$", "\\$").replace("\n", "  \n")


def choices_from_tool_message(content: str) -> list[dict]:
    """The choices of a "needs_clarification" or "category_listing" result; `[]` for anything else,
    never an exception."""
    if not isinstance(content, str):
        return []
    try:
        payload = json.loads(content)
    except ValueError:
        return []
    if not isinstance(payload, dict) or payload.get("status") not in ("needs_clarification", "category_listing"):
        return []
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return []
    return [choice for choice in choices if isinstance(choice, dict) and isinstance(choice.get("id"), str)]


def clarification_groups(messages: list[Any]) -> list[dict]:
    """Every clarification among one turn's messages, in order: [{"heading", "query", "choices"}].

    `query` is the query of the `search_products` call the result answers (matched by tool call
    id), or None without a match. The heading names that query; without one it is the tool's own
    question.
    """
    queries = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            args = call.get("args")
            if isinstance(args, dict) and isinstance(args.get("query"), str):
                queries[call.get("id")] = args["query"]
    groups = []
    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue
        choices = choices_from_tool_message(message.content)
        if not choices:
            continue
        query = queries.get(getattr(message, "tool_call_id", None))
        if query:
            heading = f'Choices for "{query}"'
        else:  # the content is a JSON object here: it had choices
            heading = json.loads(message.content).get("question") or "Which one did you mean?"
        groups.append({"heading": heading, "query": query or None, "choices": choices})
    return groups


def choice_message(product_id: str, query: str | None) -> str:
    """What a click on a choice sends: it names the query, since two items may offer one product."""
    return f'I choose {product_id} for "{query}"' if query else f"I choose {product_id}"


def choice_label(choice: dict) -> str:
    """Button text for one choice: id, name and price, with the row's currency when it gives one."""
    price = choice.get("price")
    if isinstance(price, (int, float)) and not isinstance(price, bool):
        unit = f" per {choice['uom']}" if choice.get("uom") else ""
        amount = _money(price, choice["currency"]) if choice.get("currency") else f"{price:.2f}"
        price_text = f"{amount}{unit}"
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


def catalog_categories(products: list[dict]) -> list[str]:
    """The distinct category names, sorted."""
    return sorted({str(product.get("category")) for product in products})


def catalog_rows(products: list[dict], category: str | None = None) -> list[dict]:
    """The read-only catalog table: id, code, name, category, price, unit, stock, sorted by
    category then id; only `category`'s products unless it is None or ALL_CATEGORIES.

    Price and stock are text ("unavailable", "unknown" for nulls) so each column has one type.
    """
    rows = []
    for product in products:
        if category not in (None, ALL_CATEGORIES) and product.get("category") != category:
            continue
        price, stock = product.get("price"), product.get("stock")
        if price is None:
            price_text = UNAVAILABLE
        else:
            price_text = _money(price, product["currency"]) if product.get("currency") else f"{price:.2f}"
        rows.append({"id": product.get("id"), "code": product.get("code"), "name": product.get("name"),
                     "category": product.get("category"), "price": price_text, "unit": product.get("uom"),
                     "stock": "unknown" if stock is None else str(stock)})
    return sorted(rows, key=lambda row: (str(row["category"]), str(row["id"])))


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
