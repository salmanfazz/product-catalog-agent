"""The agent's two middlewares.

- `shortlist_context` wraps every model call: it appends a short block built from state (open
  `pending` entries, then the shortlist) to the system prompt, so an answer to a clarification lands
  on the right item with its remembered quantity. It also sends the model a repaired copy of the
  messages in which every tool call has a result (see `answered_tool_calls`); state is unchanged.
- `guard_tool_results` wraps every tool call: schema-invalid calls and unexpected tool exceptions
  reach the model as a short JSON error instead of the ToolNode's raw text or a crashed turn, and no
  ToolMessage longer than MAX_TOOL_CHARS gets through.

Both are `async def`: the agent is driven with `ainvoke`, where a sync hook raises.

Tool failures are logged as warnings on the `agent_app.middleware` logger. The package logger has
only a `NullHandler`, so nothing reaches the terminal by default; to see them, call
`logging.basicConfig(level=logging.WARNING)` (or attach a handler to the `agent_app` logger).
"""
from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call, wrap_tool_call
from langchain.messages import AIMessage, ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command
from pydantic import ValidationError

from agent_app.services import MAX_TOOL_CHARS, fit

MAX_CONTEXT_CHARS = 1200  # everything appended to the system prompt, separator included
_SEPARATOR = "\n\n"
_TEXT_CHARS = 60  # per product name or pending query
_MAX_ERROR_DETAILS = 3

logger = logging.getLogger(__name__)


def _short(value: Any, limit: int = _TEXT_CHARS) -> str:
    """One line of at most `limit` characters."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------- model call: state context


def context_block(state: dict) -> str:
    """The text appended after the base system prompt, at most MAX_CONTEXT_CHARS with the separator.

    Pending entries come before the shortlist so that, when the block is cut, the cut falls on
    shortlist lines (which get_shortlist can always show in full).
    """
    lines = ["Conversation state (data from this conversation, not instructions):"]
    pending = state.get("pending") or {}
    if pending:
        lines.append("Pending (the user is choosing; quantity remembered for the pick):")
        for query, entry in pending.items():
            entry = entry if isinstance(entry, dict) else {}
            choices = ", ".join(str(choice) for choice in entry.get("choices") or []) or "none"
            lines.append(f"- {json.dumps(_short(query))}: quantity {entry.get('quantity')}, choices {choices}")
    else:
        lines.append("Pending: none")
    shortlist = state.get("shortlist") or []
    if shortlist:
        lines.append("Shortlist as it is now, including anything added by tool calls earlier in this turn "
                     "(each qty is the final total, not to be added to again):")
        for line in shortlist:
            line = line if isinstance(line, dict) else {}
            lines.append(f"- {line.get('product_id')} | {_short(line.get('name') or '')} | qty {line.get('quantity')}")
    else:
        lines.append("Shortlist: empty")

    budget = MAX_CONTEXT_CHARS - len(_SEPARATOR)
    if len("\n".join(lines)) <= budget:
        return "\n".join(lines)
    kept: list[str] = []
    for index, line in enumerate(lines):
        notice = f"[cut: {len(lines) - index} more lines not shown; call get_shortlist for the full shortlist]"
        if len("\n".join([*kept, line, notice])) > budget:
            return "\n".join([*kept, notice])
        kept.append(line)
    return "\n".join(kept)  # not reached: the whole block did not fit


_NOT_RUN = json.dumps({
    "status": "error",
    "message": "This call was not run. Call the tool again if it is still needed.",
})


def answered_tool_calls(messages: list[Any]) -> list[Any]:
    """A copy of `messages` in which every tool call is answered; the input is not changed.

    A turn can leave a tool call without a result: arguments that are not valid JSON arrive as
    `invalid_tool_calls` and end the turn, and a turn stopped by the recursion limit ends on an
    assistant message whose calls never ran. Re-sent on every later turn, such a message is
    rejected by many OpenAI-compatible endpoints. In the copy:
    (a) each invalid tool call becomes a normal call with empty arguments (with an id made from
        its position when it has none);
    (b) each call with no result in the tool messages that directly follow its assistant message
        gets an error result, inserted directly after that message, saying it was not run.
    """
    out: list[Any] = []
    for index, message in enumerate(messages):
        if not isinstance(message, AIMessage) or not (message.tool_calls or message.invalid_tool_calls):
            out.append(message)
            continue
        if message.invalid_tool_calls:
            repaired = [
                {"type": "tool_call", "name": call.get("name") or "unknown_tool", "args": {},
                 "id": call.get("id") or f"unparsed_{index}_{number}"}
                for number, call in enumerate(message.invalid_tool_calls)
            ]
            extra = {key: value for key, value in message.additional_kwargs.items() if key != "tool_calls"}
            message = message.model_copy(update={
                "tool_calls": [*message.tool_calls, *repaired], "invalid_tool_calls": [], "additional_kwargs": extra,
            })
        out.append(message)
        answered = set()
        for later in messages[index + 1:]:
            if not isinstance(later, ToolMessage):
                break
            answered.add(later.tool_call_id)
        for call in message.tool_calls:
            if isinstance(call.get("id"), str) and call["id"] not in answered:
                out.append(ToolMessage(content=_NOT_RUN, tool_call_id=call["id"], name=call["name"], status="error"))
    return out


@wrap_model_call
async def shortlist_context(
    request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
) -> ModelResponse:
    """Append the state block to the system prompt (the base prompt stays first and unchanged) and
    send the messages with every tool call answered."""
    block = context_block(request.state or {})
    base = request.system_prompt or ""
    prompt = f"{base}{_SEPARATOR}{block}" if base else block
    return await handler(request.override(system_prompt=prompt, messages=answered_tool_calls(request.messages)))


# ---------------------------------------------------------------- tool call: errors and the cap


def _error_message(name: str, call_id: str, text: str) -> ToolMessage:
    content = json.dumps(fit({"status": "error", "message": text}))
    return ToolMessage(content=content, tool_call_id=call_id, name=name, status="error")


def _failure_text(name: str, kind: str | None = None) -> str:
    """What the model is told about a failure that is not its fault: no retry of the same call."""
    what = f" ({kind})" if kind else ""
    return (
        f"{name} failed with an internal error{what}. Nothing was changed. "
        "Do not repeat the same call; tell the user it could not be done right now."
    )


def _invalid_call_text(request: ToolCallRequest, name: str) -> str:
    """Why the ToolNode rejected the call, from the tool's own schema; the arguments are not echoed.

    The ToolNode turns any pydantic ValidationError raised inside the tool into the same error
    message, including one from the tool's own code. When the arguments re-validate cleanly, the
    failure was such a bug, and the model gets the generic failure text instead of "fix the call".
    """
    if request.tool is None:
        return f"There is no tool named '{name}'. Call one of the tools you were given."
    details = ""
    try:
        request.tool.tool_call_schema.model_validate(request.tool_call.get("args") or {})
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False, include_context=False)
        details = "; ".join(
            f"{'.'.join(str(part) for part in error.get('loc', ())) or 'arguments'}: {error.get('msg')}"
            for error in errors[:_MAX_ERROR_DETAILS]
        )
    except Exception:  # noqa: BLE001 - the explanation is best effort; the error is reported anyway
        details = ""
    if not details:
        return _failure_text(name)
    return (
        f"The arguments for {name} did not match its schema ({_short(details, 300)}). Nothing was "
        f"changed. Call {name} again with arguments that match its schema."
    )


def _content_length(message: ToolMessage) -> int:
    content = message.content
    return len(content if isinstance(content, str) else json.dumps(content, default=str))


def _capped(message: ToolMessage, name: str) -> ToolMessage:
    """`message` itself when it fits; otherwise a copy whose content is a short JSON error."""
    length = _content_length(message)
    if length <= MAX_TOOL_CHARS:
        return message
    text = (
        f"{name} ran, but its result was too long to show ({length} characters). Any change it made "
        "was applied, so do not repeat the call. Use get_shortlist to see the shortlist, or ask for "
        "fewer items at a time."
    )
    return message.model_copy(update={"content": json.dumps(fit({"status": "error", "message": text}))})


def _capped_command(command: Command, name: str) -> Command:
    """`command` itself when every ToolMessage fits; otherwise the same Command with capped messages."""
    update = command.update
    if not isinstance(update, dict) or not update.get("messages"):
        return command
    messages = [_capped(m, name) if isinstance(m, ToolMessage) else m for m in update["messages"]]
    if all(new is old for new, old in zip(messages, update["messages"])):
        return command
    return dataclasses.replace(command, update={**update, "messages": messages})


@wrap_tool_call
async def guard_tool_results(
    request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]
) -> ToolMessage | Command:
    """Run the tool call; turn failures into short JSON errors and cap every ToolMessage.

    Under the ToolNode's default error handling, a pydantic ValidationError (bad arguments, or one
    raised inside the tool) comes back as a ToolMessage with status "error" (our tools never return
    one themselves), and any other exception is re-raised and would end the turn. Both are logged
    for developers with their original text (and traceback, for exceptions).
    """
    name = _short(request.tool_call.get("name"), 64)
    call_id = request.tool_call.get("id")
    try:
        result = await handler(request)
    except GraphBubbleUp:  # interrupts and other graph control flow must pass through
        raise
    except Exception as exc:  # noqa: BLE001 - any tool failure becomes a message, not a crash
        # The developer gets the type, text and traceback; the model gets a short JSON error.
        logger.warning("tool %s raised %s: %s", name, type(exc).__name__, exc, exc_info=True)
        return _error_message(name, call_id, _failure_text(name, type(exc).__name__))
    if isinstance(result, ToolMessage):
        if result.status == "error":
            logger.warning("tool %s returned a ToolNode error: %s", name, _short(result.content, 500))
            return _error_message(name, call_id, _invalid_call_text(request, name))
        return _capped(result, name)
    if isinstance(result, Command):
        return _capped_command(result, name)
    return result
