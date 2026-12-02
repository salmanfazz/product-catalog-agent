"""The four tools: search_products, get_product_details, add_to_shortlist, get_shortlist.

A request for a whole category is not ranked: `search_products` returns every product of the
category (`_categories_named` decides), since a ranking shows at most five products and fills the
list from other categories.

Every payload the model reads goes through `fit` (the 2,000-character cap). Tools that change
state return a `Command` carrying their own ToolMessage (built by `_message`); the read-only
`get_shortlist` returns a dict.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
from typing import Annotated, Any

from langchain.messages import ToolMessage
from langchain.tools import BaseTool, InjectedState, InjectedToolCallId, tool
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema

from agent_app.search import HybridSearch, tokenise
from agent_app.services import Catalog, choice_row, compact_row, fit
from agent_app.state import Replace, ShortlistItem, shortlist_totals
from catalog import ProductNotFound

MAX_QUANTITY = 10_000
MAX_CHOICES = 5

# Quantities are typed `Any` so that "5", 2.5, True, 0 reach `valid_quantity` unchanged and come
# back as a per-item status (a plain `int` would coerce "5" -> 5 and True -> 1, and reject 2.5 for
# the whole call). The model is shown an integer with no bounds, so it sends 0 or 20,000 as the
# user gave it; the valid range is in the description and the tool reports anything outside it.
Quantity = Annotated[
    Any,
    WithJsonSchema({"type": "integer"}),
    Field(description="Number of units, exactly as the user gave it. Valid: a whole number from 1 to 10,000; "
                      "an invalid value is reported by the tools, so do not reject it yourself. Leave it out "
                      "when the user is not asking to add the product."),
]

_UNKNOWN_ID = "unknown_id: no product has that id; use search_products to find it."
_BAD_QUANTITY = "invalid_quantity: quantity must be a whole number from 1 to 10,000."
_CLARIFY_NOTE = (
    'Before replying, add any other items from this request whose search returned "selected" in one '
    "add_to_shortlist call. Then show this question and these choices; this item is added after the user picks."
)
HOW_MANY = "How many would you like to add to your shortlist?"
# Words of a browsing request that name no product: "show me all the fasteners", "what tools do you have?".
_FILLER = frozenset(
    "a all an and any are available browse can categories category do every everything for from get give got "
    "have i in is items list me of our please product products range s see sell show the there to under want "
    "what which whole you your".split()
)
_QUANTITY_NOT_REMEMBERED = (
    "The quantity given was not valid (it must be a whole number from 1 to 10,000) and was not kept."
)


def _selected_note(product_id: str, quantity: Any) -> str:
    """What to do with a selected product when the user gave a quantity (any value, 0 included)."""
    shown = json.dumps(quantity, default=str)
    shown = shown if len(shown) <= 12 else "as the user gave it"
    return (f"If the user asked to add this, include {product_id} with quantity {shown} in the one "
            "add_to_shortlist call you make before replying, even if another item still needs a choice.")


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
        Quantity, Field(description="Required. Number of units, exactly as the user gave it. A value that is "
                                    "not a whole number from 1 to 10,000 comes back as invalid_quantity, so "
                                    "do not reject it yourself.")
    ] = None
    # Only picks which pending entry an added line answers; any value is accepted and never an error.
    for_query: Annotated[
        Any, WithJsonSchema({"type": "string"}),
        Field(description="Optional. When this item is the user's pick for a pending clarification: "
                          "copy the query text inside the quotes from the pending list. Omit it otherwise."),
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


def _query_key(value: Any) -> str | None:
    """`value` stripped and casefolded for comparing queries; None when it is not a non-blank string."""
    return (value.strip().casefold() or None) if isinstance(value, str) else None


def _clears_for(answers: list[tuple[ShortlistItem, Any]], pending: dict) -> dict[str, None]:
    """The pending entries the added lines answer: at most one per added line.

    `answers` pairs each added line with the item's `for_query`. Among the entries whose choices
    contain the added id, a line clears the one its `for_query` names (ignoring case and surrounding
    spaces); without such a match, the first whose remembered quantity equals the added quantity,
    otherwise the oldest. Another open item that offers the same product keeps its quantity.
    """
    cleared: dict[str, None] = {}
    for line, for_query in answers:
        offering = [key for key, entry in pending.items() if key not in cleared and isinstance(entry, dict)
                    and line["product_id"] in (entry.get("choices") or [])]
        if offering:
            wanted = _query_key(for_query)
            named = [key for key in offering if wanted is not None and _query_key(key) == wanted]
            same = [key for key in offering if pending[key].get("quantity") == line["quantity"]]
            cleared[(named or same or offering)[0]] = None
    return cleared


def _short_name(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


_NOT_PENDING = (
    "No quantity is pending for this product. If the user asked to add it, call add_to_shortlist "
    "with their quantity; if not, give these details and end the reply without asking anything."
)


def _pick_note(product_id: str) -> str:
    """After details of a product the user was shown as a choice, with no quantity given anywhere."""
    return ("No quantity is pending for this product. If the user's message gave a quantity to add, call "
            "add_to_shortlist with it. Otherwise give these details and end the reply with the question below; "
            f"when the user answers with a number, call add_to_shortlist with {product_id} and that number.")


def _awaits_quantity(product_id: str, state: dict) -> bool:
    """True when `product_id` was among the choices of a search result in this conversation (a
    clarification or a category listing) and is not on the shortlist yet: the user is choosing it,
    so the reply asks how many. A typed id that was never offered is a look, and asks nothing.
    """
    if any(isinstance(line, dict) and line.get("product_id") == product_id for line in state.get("shortlist") or []):
        return False
    for message in state.get("messages") or []:
        content = getattr(message, "content", None)
        if getattr(message, "type", None) != "tool" or not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except ValueError:
            continue
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if isinstance(choices, list) and any(isinstance(c, dict) and c.get("id") == product_id for c in choices):
            return True
    return False


def _categories_named(query: str, category: str | None, names: list[str]) -> list[str]:
    """The categories a browsing request asks for in full; `[]` when it is a product search.

    The query's words, without filler ("show", "me", "the", ...), must all be whole words of a
    category's name: "fasteners", "show me the cables and wiring", "tools" (Hand Tools and Power
    Tools). With `category` (a name from `names`), only that one, and also when no word is left
    ("everything" in Fasteners). "electrical" is not "electricals", and "cable" or "pvc cables" is
    a product search.
    """
    words = {name: set(tokenise(name)) for name in names}
    in_a_name = set().union(*words.values()) if words else set()
    wanted = {token for token in tokenise(query) if token not in _FILLER or token in in_a_name}
    if category is not None:
        return [category] if wanted <= words[category] else []
    return [name for name in names if wanted and wanted <= words[name]]


def _last_user_text(state: dict) -> str:
    for message in reversed(state.get("messages") or []):
        if getattr(message, "type", None) == "human":
            content = message.content
            if isinstance(content, str):
                return content
            return " ".join(block.get("text", "") for block in content if isinstance(block, dict))
    return ""


# Bounded, and no opening quote inside: linear even on a flood of unclosed quotes. A real query is
# never longer than 200 characters.
_FOR_QUERY = re.compile(r'\bfor\s+["\u201c]([^"\u201c\u201d]{0,200})["\u201d]', re.IGNORECASE)


def _details_note(product_id: str, state: dict) -> str:
    """What the model does after get_product_details: add the pick for its pending entry, or stop.

    When the user's last message names a query as `for "X"`, only an open entry for X (compared
    after strip + casefold) that offers the id counts; with none, nothing is pending for this pick
    (a stale entry is not answered by a pick from another question). Otherwise, among open entries
    offering the id, the one whose query the message contains (the longest) is named, else the
    oldest. The query is shown as the pending list shows it (spaces collapsed, at most 60
    characters), so the model can copy it into for_query. The add is conditional on a pick.
    """
    pending = state.get("pending") or {}
    offering = [(query, entry) for query, entry in pending.items()
                if isinstance(query, str) and isinstance(entry, dict) and valid_quantity(entry.get("quantity"))
                and product_id in (entry.get("choices") or [])]
    said = _last_user_text(state)
    quoted = _FOR_QUERY.search(said)
    if quoted:
        wanted = quoted.group(1).strip().casefold()
        offering = [pair for pair in offering if pair[0].strip().casefold() == wanted]
    if not offering:
        return _NOT_PENDING
    named = [pair for pair in offering if pair[0].strip() and pair[0].strip().casefold() in said.casefold()]
    query, entry = max(named, key=lambda pair: len(pair[0])) if named else offering[0]
    shown = _short_name(" ".join(query.split()))
    quantity = entry["quantity"]
    return (f'Quantity {quantity} is remembered for "{shown}". Only if the user\'s message chose this product '
            f'from that question\'s choices (for example "the second one" or "I choose {product_id}"), call '
            f'add_to_shortlist with {product_id}, quantity {quantity} and for_query "{shown}"; if it asked about '
            f'the product (for example "what is {product_id}"), give the details and end the reply.')


def build_tools(catalog: Catalog, search: HybridSearch) -> list[BaseTool]:
    suggestions = sorted(catalog.categories())  # every real category name: the model cannot guess them

    @tool
    async def search_products(
        query: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        quantity: Quantity = None,
        category: str | None = None,
    ) -> Command:
        """Find products by name, code or description; optionally only in one category.

        Pass `quantity` when the user asked to add and said how many, so it is remembered while they
        choose.
        Returns JSON with "status": "selected" (one confident match in "product", now the
        selected product), "needs_clarification" (up to 5 "choices" to show the user; after they
        pick one, call get_product_details for the picked id, then add_to_shortlist with the
        remembered quantity if one is pending), "category_listing" (the query asked for a whole
        category: every product of it in "choices", all to be shown) or "no_results" (with every
        category name in "suggestions"). When a quantity was given, a "note" says what to add
        before replying (a "selected" result, or a clarification with a valid quantity).
        Scores and "confidence" are 0..1. A category the catalog does not have is ignored: all
        categories are searched and "category_note" says so.
        """
        category = (category or "").strip() or None
        if quantity is None:  # browsing; with a quantity the user is adding one product: ranked below
            known = next((name for name in suggestions if category and name.strip().casefold() == category.casefold()), None)
            named = _categories_named(query, known, suggestions)
            if named:
                rows = [{**choice_row(row), **({"category": name} if len(named) > 1 else {})}
                        for name in named for row in catalog.in_category(name)]
                payload = {
                    "status": "category_listing",
                    "categories": named,
                    "count": len(rows),
                    "choices": rows,
                    "note": f"These are all {len(rows)} products in {' and '.join(named)}. Show every one on its "
                            "own line with id, name and price: add none and leave none out. Ask nothing.",
                }
                return Command(update={"messages": [_message(payload, tool_call_id)]})
        category_note = None
        if category is not None and not catalog.in_category(category):
            category_note = f"No category named '{_short_name(category)}'; searched all categories."
            category = None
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
            if quantity is not None:
                payload["note"] = _selected_note(row["id"], quantity)
        else:
            payload = {
                "status": "needs_clarification",
                "confidence": _score(hits[0].score),
                "question": "Which one did you mean?",
                "choices": [{**choice_row(catalog.get(hit.id)), "score": _score(hit.score)} for hit in hits],
            }
            if valid_quantity(quantity):
                update["pending"] = {query: {"quantity": quantity, "choices": [hit.id for hit in hits]}}
                payload["note"] = _CLARIFY_NOTE
            elif quantity is not None:
                payload["quantity_note"] = _QUANTITY_NOT_REMEMBERED
        if category_note:
            payload["category_note"] = category_note
        update["messages"] = [_message(payload, tool_call_id)]
        return Command(update=update)

    @tool
    def get_product_details(
        product_id: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict | None, InjectedState] = None,
    ) -> Command:
        """Full details for one product id (e.g. P-0001): price, currency, stock, unit and description.

        Makes it the selected product. A "note" says what to do next: add it for the pending
        clarification it answers, ask the "question" (how many) when the product was one of the
        choices shown and no quantity was given, or give the details and stop. An unknown id
        returns "status": "not_found".
        """
        row = _lookup(catalog, product_id)
        if row is None:
            payload = {
                "status": "not_found",
                "message": f"No product has id '{product_id}'. Use search_products to find it by name or code.",
            }
            return Command(update={"messages": [_message(payload, tool_call_id)]})
        payload = {**row, "note": _details_note(row["id"], state or {})}
        if payload["note"] is _NOT_PENDING and _awaits_quantity(row["id"], state or {}):
            payload.update(note=_pick_note(row["id"]), question=HOW_MANY)
        return Command(update={"selected_product": compact_row(row), "messages": [_message(payload, tool_call_id)]})

    @tool
    def add_to_shortlist(
        items: list[ShortlistRequest],
        tool_call_id: Annotated[str, InjectedToolCallId],
        state: Annotated[dict, InjectedState],
        replace: bool = False,
    ) -> Command:
        """Add one or more products to the shortlist in one call; adding a listed id sums quantities.

        `items`: [{"product_id": "P-0001", "quantity": 5}, ...]; an item that is the user's pick for a
        pending clarification may add "for_query" (that query). `replace=true` swaps the whole
        shortlist for the valid items (with `items=[]` it clears it). Returns every item's status in
        the order given: "added", "invalid_quantity" or "unknown_id"; only added items change the
        shortlist, and if none is valid the shortlist is left as it was.
        """
        results, added, for_queries = [], [], []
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
            for_queries.append(item.for_query)
            results.append({**result, "status": "added"})

        update: dict[str, Any] = {}
        if added or (replace and not items):
            update["shortlist"] = Replace(added) if replace else added
        answers = list(zip(added, for_queries))
        if replace:  # lines for products already listed edit the list; they answer no clarification
            listed = {line.get("product_id") for line in state.get("shortlist") or [] if isinstance(line, dict)}
            answers = [(line, query) for line, query in answers if line["product_id"] not in listed]
        stale = _clears_for(answers, state.get("pending") or {})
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
        totals, unpriced = shortlist_totals(lines)
        payload = {"items": lines, "totals": totals, "unpriced": unpriced}
        if unpriced:
            payload["note"] = f"No price for {', '.join(unpriced)}; not included in the totals."
        return fit(payload)

    tools = [search_products, get_product_details, add_to_shortlist, get_shortlist]
    for each in tools:  # the model is sent `description` as written: drop docstring indentation
        each.description = inspect.cleandoc(each.description)
    return tools
