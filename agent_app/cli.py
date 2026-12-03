"""Terminal chat loop over the catalog agent: `.venv/bin/python -m agent_app.cli`.

`run_turn` is the reusable part (no printing, no files); `main` wraps it in a prompt loop with an
optional markdown transcript (`--transcript PATH`) and a tool trace on screen (`--trace`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import anthropic
import httpx
import openai
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from agent_app.agent import build_agent
from agent_app.config import ConfigError, make_model
from agent_app.search import HybridSearch
from agent_app.services import Catalog

EMPTY_REPLY = (
    "The assistant returned an empty reply. Anything done before it was kept, so check the shortlist "
    "before repeating a request to add."
)
_KEPT = "Anything done before the error was kept, so check the shortlist before repeating a request to add."
QUIT_WORDS = {"quit", "exit"}
GREETING = "Product catalog assistant. Type a request, or 'quit' to leave (Ctrl-C or Ctrl-D also work)."


# ---------------------------------------------------------------- one turn


def _content_text(content: Any) -> str:
    """Plain text of a message content: a string, or a list of blocks (join the text parts)."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def _error_line(exc: Exception) -> str:
    """One line saying what went wrong and what to do. Only the exception type is ever shown.

    Tool calls made before the failure were kept (an add stays added), so no line says to resend.
    """
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError,
                        anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        what = "Authentication problem: the model provider rejected the API key. Check LLM_API_KEY in .env, then try again."
    elif isinstance(exc, (openai.RateLimitError, anthropic.RateLimitError)):
        what = "Rate limit: the model provider is limiting requests. Wait a minute, then try again."
    elif isinstance(exc, (openai.APITimeoutError, anthropic.APITimeoutError, httpx.TimeoutException, TimeoutError)):
        what = "Timeout: the model provider took too long to answer. Try again."
    elif isinstance(exc, (openai.APIConnectionError, anthropic.APIConnectionError, httpx.TransportError, ConnectionError)):
        what = "Connection problem: could not reach the model provider. Check your network, then try again."
    elif isinstance(exc, GraphRecursionError):
        what = "The assistant took too many steps on this request and stopped. Rephrase it or split it into smaller requests."
    else:
        what = f"Unexpected error ({type(exc).__name__}). If it keeps happening, check the model settings in .env."
    return f"{what} {_KEPT}"


async def run_turn(agent: Any, thread_id: str, user_text: str) -> str:
    """Send one user message on `thread_id`; return the assistant's reply as plain text.

    A failing call returns a one-line explanation instead of raising, and the thread stays usable.
    """
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = await agent.ainvoke({"messages": [HumanMessage(user_text)]}, config)
    except Exception as exc:  # not BaseException: Ctrl-C must still stop the program
        return _error_line(exc)
    replies = [m for m in result["messages"] if isinstance(m, AIMessage)]
    text = _content_text(replies[-1].content).strip() if replies else ""
    return text or EMPTY_REPLY


async def thread_messages(agent: Any, thread_id: str) -> list[Any]:
    """The thread's messages so far. Take the length before a turn; `messages[before:]` is the turn."""
    state = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    return list(state.values.get("messages", []))


def tool_events(messages: list[Any]) -> list[tuple[str, str]]:
    """('call', 'name {compact json args}') and ('result', content) pairs, in order."""
    events = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                args = json.dumps(call["args"], separators=(",", ":"), ensure_ascii=False)
                events.append(("call", f"{call['name']} {args}"))
        elif isinstance(message, ToolMessage):
            events.append(("result", _content_text(message.content)))
    return events


def _result_summary(content: str) -> str:
    try:
        status = json.loads(content).get("status")
    except (ValueError, AttributeError):
        status = None
    return f"status: {status}" if status else " ".join(content.split())[:80]


# ---------------------------------------------------------------- transcript


def _fence(text: str) -> str:
    longest = max((len(run) for run in text.replace("\n", " ").split(" ") if set(run) == {"`"}), default=0)
    return "`" * max(3, longest + 1)


def _turn_markdown(user_text: str, events: list[tuple[str, str]], reply: str) -> str:
    out = [f"## User\n\n{user_text}\n"]
    for kind, text in events:
        fence = _fence(text)
        label = "Tool call" if kind == "call" else "Tool result"
        out.append(f"### {label}\n\n{fence}\n{text}\n{fence}\n")
    out.append(f"## Assistant\n\n{reply}\n")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- the loop


@contextmanager
def _ctrl_c_interrupts_the_prompt() -> Iterator[None]:
    """Let Ctrl-C raise KeyboardInterrupt inside a blocking read.

    `asyncio.run` replaces the SIGINT handler with one that only cancels the main task, which a
    blocking `input()` cannot see until a line is entered. The previous handler is put back after.
    """
    try:
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    except ValueError:  # not the main thread: signals cannot be changed here
        yield
        return
    try:
        yield
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


async def _chat(agent, thread_id, search, args, read_line, write, transcript) -> None:
    write("Loading the product index (the first run also downloads the embedding model)...")
    try:
        search.rank("warm up")
    except Exception as exc:
        write(f"Could not load the index now ({type(exc).__name__}); the first search will try again.")
    write(GREETING)
    while True:
        try:
            with _ctrl_c_interrupts_the_prompt():
                line = read_line("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            write("")
            return
        if not line:
            continue
        if line.lower() in QUIT_WORDS:
            return
        before = len(await thread_messages(agent, thread_id))
        reply = await run_turn(agent, thread_id, line)
        events = tool_events((await thread_messages(agent, thread_id))[before:])
        if args.trace:
            for kind, text in events:
                write(f"  -> {text}" if kind == "call" else f"  <- {_result_summary(text)}")
        write(f"assistant> {reply}\n")
        if transcript is not None:
            transcript.write(_turn_markdown(line, events, reply))
            transcript.flush()


def main(
    argv: list[str] | None = None,
    *,
    model_factory: Callable[[], Any] = make_model,
    search: Any = None,
    read_line: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> int:
    """Run the chat loop. Returns 0 on a normal exit, nonzero when setup fails.

    `model_factory`, `search`, `read_line` and `write` are test seams.
    """
    parser = argparse.ArgumentParser(prog="agent_app.cli", description="Chat with the product catalog agent.")
    parser.add_argument("--transcript", metavar="PATH", help="append the conversation to this markdown file")
    parser.add_argument("--trace", action="store_true",
                        help="also show each tool call and each result's status (or its start, when it has none)")
    args = parser.parse_args(argv)

    try:
        model = model_factory()
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    transcript = None
    if args.transcript:
        try:
            transcript = open(args.transcript, "a", encoding="utf-8")
        except OSError as exc:
            print(f"Cannot write the transcript file: {exc.strerror or type(exc).__name__}", file=sys.stderr)
            return 2

    catalog = getattr(search, "catalog", None)  # the search's own catalog, when it has one
    if catalog is None:
        catalog = Catalog()
    search = search if search is not None else HybridSearch(catalog)
    agent = build_agent(model, checkpointer=InMemorySaver(), catalog=catalog, search=search)
    thread_id = uuid.uuid4().hex
    try:
        if transcript is not None:
            transcript.write(f"# Chat session {thread_id}\n\n")
        asyncio.run(_chat(agent, thread_id, search, args, read_line, write, transcript))
    except KeyboardInterrupt:
        write("")
    finally:
        if transcript is not None:
            transcript.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
