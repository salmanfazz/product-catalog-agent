"""The terminal chat loop: run_turn, the transcript and main.

Every test drives the real `build_agent` graph with a `ScriptedChatModel` and an in-memory
checkpointer. Search is the real catalog with the fake embedder; there is no network, no API key
and no embedding model, and `main` is given its model and I/O through its test seams, so nothing
here reads the real `.env`.
"""
from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import anthropic
import httpx
import openai
import pytest
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_app import cli
from agent_app.agent import build_agent
from agent_app.config import make_model
from tests.scripted_model import ScriptedChatModel

KEY = "placeholder-not-a-real-key"


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def make_agent(replies, search):
    model = ScriptedChatModel(replies)
    agent = build_agent(model, checkpointer=InMemorySaver(), catalog=search.catalog, search=search)
    return agent, model


def run_main(argv, lines, replies, search, *, model_factory=None):
    """Run `cli.main` with scripted input lines; returns (exit code, printed lines, model)."""
    model = ScriptedChatModel(replies)
    feed = iter(lines)
    printed: list[str] = []

    def read_line(prompt: str) -> str:
        try:
            item = next(feed)
        except StopIteration:
            raise EOFError from None
        if isinstance(item, BaseException):
            raise item
        return item

    code = cli.main(
        argv,
        model_factory=model_factory or (lambda: model),
        search=search,
        read_line=read_line,
        write=printed.append,
    )
    return code, printed, model


# ---------------------------------------------------------------- run_turn


async def test_run_turn_returns_reply_text(search):
    agent, _ = make_agent([AIMessage("Hello there.")], search)

    assert await cli.run_turn(agent, "t1", "hi") == "Hello there."


async def test_run_turn_joins_text_blocks_and_falls_back_when_empty(search):
    blocks = AIMessage(content=[{"type": "text", "text": "Two "}, {"type": "text", "text": "parts."}])
    agent, _ = make_agent([blocks, AIMessage("")], search)

    assert await cli.run_turn(agent, "t1", "hi") == "Two parts."
    fallback = await cli.run_turn(agent, "t1", "again")
    assert fallback == cli.EMPTY_REPLY and "\n" not in fallback


@pytest.mark.parametrize(
    ("error", "word"),
    [
        (openai.AuthenticationError("bad", response=httpx.Response(401, request=httpx.Request("POST", "http://x")), body=None), "authentication"),
        (openai.RateLimitError("slow", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None), "rate limit"),
        (openai.APITimeoutError(request=httpx.Request("POST", "http://x")), "timeout"),
        (openai.APIConnectionError(request=httpx.Request("POST", "http://x")), "connection"),
        (anthropic.AuthenticationError("bad", response=httpx.Response(401, request=httpx.Request("POST", "http://x")), body=None), "authentication"),
        (anthropic.RateLimitError("slow", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None), "rate limit"),
        (anthropic.APITimeoutError(request=httpx.Request("POST", "http://x")), "timeout"),
        (anthropic.APIConnectionError(request=httpx.Request("POST", "http://x")), "connection"),
        (RuntimeError(f"boom with {KEY} inside"), "unexpected error (runtimeerror)"),
    ],
)
async def test_run_turn_converts_model_exception_to_message(search, monkeypatch, error, word):
    monkeypatch.setenv("LLM_API_KEY", KEY)
    agent, _ = make_agent([error], search)

    message = await cli.run_turn(agent, "t1", "hi")

    assert word in message.lower()
    assert word.startswith("unexpected") or "unexpected error" not in message.lower()  # not just the class name
    assert "\n" not in message and message.strip()
    assert KEY not in message
    # changes made before the error are kept: resending an add would double it
    assert "send your message again" not in message.lower()
    assert "was kept" in message and "check the shortlist before repeating a request to add" in message


async def test_empty_reply_after_an_add_says_the_add_was_kept(search):
    replies = [tool_call("add_to_shortlist", {"items": [{"product_id": "P-0001", "quantity": 5}]}, "a1"), AIMessage("")]
    agent, _ = make_agent(replies, search)

    reply = await cli.run_turn(agent, "t1", "add 5 of P-0001")

    assert reply == cli.EMPTY_REPLY and "\n" not in reply
    assert "was kept" in reply and "check the shortlist before repeating a request to add" in reply
    state = (await agent.aget_state({"configurable": {"thread_id": "t1"}})).values
    assert [(line["product_id"], line["quantity"]) for line in state["shortlist"]] == [("P-0001", 5)]


async def test_run_turn_reports_a_runaway_turn_in_its_own_words(search):
    agent, _ = make_agent([tool_call("search_products", {"query": "x"}, f"s{i}") for i in range(40)], search)

    message = await cli.run_turn(agent, "t1", "find x")

    assert "too many steps" in message and "split" in message
    assert ".env" not in message  # not a settings problem
    assert "was kept" in message and "\n" not in message


def test_main_loading_line_does_not_claim_every_start_is_the_first(search):
    _, printed, _ = run_main([], [], [], search)

    assert not any("first run only" in line for line in printed)
    assert any(line.startswith("Loading the product index") for line in printed)


async def test_run_turn_after_a_failed_turn_the_same_thread_still_works(search):
    agent, _ = make_agent([RuntimeError("boom"), AIMessage("Back again.")], search)

    assert "unexpected error" in (await cli.run_turn(agent, "t1", "first")).lower()
    assert await cli.run_turn(agent, "t1", "second") == "Back again."


class StopProgram(BaseException):
    """Stands in for Ctrl-C: a BaseException that is not an Exception."""


async def test_run_turn_does_not_swallow_base_exceptions_such_as_ctrl_c():
    class Interrupted:
        async def ainvoke(self, *args, **kwargs):
            raise StopProgram


    with pytest.raises(StopProgram):
        await cli.run_turn(Interrupted(), "t1", "hi")


async def test_thread_messages_and_tool_events_describe_one_turn(search):
    replies = [tool_call("search_products", {"query": "hex bolt"}, "c1"), AIMessage("Found some.")]
    agent, _ = make_agent(replies, search)
    assert await cli.thread_messages(agent, "t1") == []

    await cli.run_turn(agent, "t1", "find a hex bolt")
    messages = await cli.thread_messages(agent, "t1")
    events = cli.tool_events(messages)

    assert isinstance(messages[0], HumanMessage)
    assert [kind for kind, _ in events] == ["call", "result"]
    assert events[0][1] == 'search_products {"query":"hex bolt"}'
    assert json.loads(events[1][1])["status"]  # a tool result: JSON text with a status
    assert isinstance(messages[1], AIMessage) and isinstance(messages[2], ToolMessage)


# ---------------------------------------------------------------- main


def test_main_missing_key_prints_setup_hint_and_returns_nonzero(monkeypatch, capsys):
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    code, printed, _ = run_main(
        [], [], [], None, model_factory=lambda: make_model(dotenv_path=None)  # no .env is read
    )

    err = capsys.readouterr().err
    assert code != 0
    assert "LLM_API_KEY" in err and ".env.example" in err
    assert "Traceback" not in err
    assert printed == []


def test_main_end_of_input_exits_cleanly_after_greeting(search):
    code, printed, model = run_main([], [], [], search)

    assert code == 0
    assert any("quit" in line for line in printed)  # the greeting says how to leave
    assert model.seen == []


@pytest.mark.parametrize("leave", ["quit", "EXIT", KeyboardInterrupt()])
def test_main_leaves_on_quit_exit_or_ctrl_c_and_skips_blank_lines(search, leave):
    code, printed, model = run_main([], ["", "   ", "hi", leave, "never read"], [AIMessage("Hello.")], search)

    assert code == 0
    assert len(model.seen) == 1  # only "hi" reached the model
    assert any("Hello." in line for line in printed)


def test_main_warms_up_search_through_the_given_search(search):
    ranked: list[str] = []
    original = search.rank
    search.rank = lambda query, *a, **k: (ranked.append(query), original(query, *a, **k))[1]

    run_main([], [], [], search)

    assert len(ranked) == 1


def test_main_warm_up_failure_prints_a_notice_and_the_loop_still_starts(search):
    def broken(*args, **kwargs):
        raise RuntimeError("no model")

    search.rank = broken
    code, printed, _ = run_main([], ["hi"], [AIMessage("Hello.")], search)

    assert code == 0
    assert any("RuntimeError" in line for line in printed)
    assert any("Hello." in line for line in printed)


def test_main_trace_prints_tool_calls_and_status(search):
    replies = [tool_call("search_products", {"query": "hex bolt"}, "c1"), AIMessage("Found.")]
    code, printed, _ = run_main(["--trace"], ["find a hex bolt"], replies, search)

    assert code == 0
    assert '  -> search_products {"query":"hex bolt"}' in printed
    assert any(line.startswith("  <- status: ") for line in printed)


def test_main_without_trace_hides_tool_activity(search):
    replies = [tool_call("search_products", {"query": "hex bolt"}, "c1"), AIMessage("Found.")]
    _, printed, _ = run_main([], ["find a hex bolt"], replies, search)

    assert not any("search_products" in line or line.startswith("  <-") for line in printed)


def test_main_session_error_does_not_end_the_session(search):
    code, printed, _ = run_main([], ["one", "two"], [RuntimeError("boom"), AIMessage("Fine.")], search)

    assert code == 0
    assert any("Unexpected error (RuntimeError)" in line for line in printed)
    assert any("Fine." in line for line in printed)


def test_transcript_file_is_written(search, tmp_path):
    path = tmp_path / "demo.md"
    path.write_text("# earlier session\n", encoding="utf-8")  # an existing file is appended to
    replies = [
        tool_call("search_products", {"query": "hex bolt"}, "c1"),
        AIMessage("Here is what I found."),
        RuntimeError("boom"),
        AIMessage("Still here."),
    ]

    code, _, _ = run_main(["--transcript", str(path)], ["find a hex bolt", "next", "and again"], replies, search)

    text = path.read_text(encoding="utf-8")
    assert code == 0
    assert text.startswith("# earlier session\n")
    positions = [
        text.index(marker)
        for marker in (
            "find a hex bolt",
            "search_products",
            '{"query":"hex bolt"}',
            '"status"',
            "Here is what I found.",
            "next",
            "Unexpected error (RuntimeError)",
            "and again",
            "Still here.",
        )
    ]
    assert positions == sorted(positions)  # user, call, result, reply, then the error turn, then the next
    assert KEY not in text


def test_transcript_cannot_be_opened_returns_nonzero_without_traceback(search, tmp_path, capsys):
    code, printed, _ = run_main(["--transcript", str(tmp_path / "missing" / "t.md")], [], [], search)

    assert code != 0
    assert "Traceback" not in capsys.readouterr().err
    assert printed == []


# ---------------------------------------------------------------- Ctrl-C in a real terminal

REPO_ROOT = Path(__file__).resolve().parent.parent

# Runs the real `cli.main` (real `input`, real asyncio.run) with a stub model and the fake embedder.
# "slow" mode makes the model hang inside a turn so Ctrl-C can arrive mid-turn.
RUNNER = """
import asyncio, sys
sys.path.insert(0, {root!r})
from langchain.messages import AIMessage
from agent_app import cli
from agent_app.search import HybridSearch
from agent_app.services import Catalog
from tests.conftest import FakeEmbedder
from tests.scripted_model import ScriptedChatModel

class HangingModel(ScriptedChatModel):
    async def _agenerate(self, *args, **kwargs):
        print("MODEL-CALL-STARTED", flush=True)
        await asyncio.sleep(60)

search = HybridSearch(Catalog(), embedder=FakeEmbedder())
model = (HangingModel if sys.argv[1] == "slow" else ScriptedChatModel)([AIMessage("hi")])
raise SystemExit(cli.main([], model_factory=lambda: model, search=search))
"""


# Ceilings, not delays: each wait returns as soon as its condition holds. They are generous so a slow
# or busy machine (cold imports, a loaded CI runner) cannot fail the test.
STARTUP_SECONDS = 90  # interpreter start, imports and the index warm-up, until the first prompt
TURN_SECONDS = 60  # from typing a line until the model call has started
EXIT_SECONDS = 30  # from Ctrl-C until the process has exited


def _as_from_a_terminal() -> None:
    """Child setup: SIGINT handled as when started from a terminal.

    A process started in the background (`cmd &`, nohup, some CI and IDE runners) inherits SIGINT as
    ignored, and Python then installs no Ctrl-C handler and asyncio.run none either: Ctrl-C during a
    model call would be ignored. That made this test fail when the suite itself ran in the
    background. A terminal never starts the chat that way, so reset SIGINT to its default here.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _wait_until_blocked(pid: int, timeout: float) -> None:
    """Return once the child is asleep (blocked reading the terminal, or in the event loop's wait).

    The marker is written just before the child blocks, and CPython's input() only notices a signal
    that interrupts its read: a SIGINT landing between the prompt being written and the read starting
    is not acted on until the next interruption. A person cannot hit that window; a test on a busy
    machine can. So Ctrl-C is sent once `ps` reports the child sleeping (one signal, as a user sends).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if not state or state.startswith(("S", "I", "Z")):  # sleeping or idle (or already gone)
            return
        time.sleep(0.05)
    raise AssertionError(f"the child never blocked within {timeout}s; last state {state!r}")


def _read_until(fd: int, marker: bytes, timeout: float) -> bytes:
    seen = b""
    deadline = time.monotonic() + timeout
    while marker not in seen:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            raise AssertionError(f"timed out waiting for {marker!r}; output so far: {seen!r}")
        try:
            chunk = os.read(fd, 4096)
        except OSError:  # the child closed the terminal
            break
        if not chunk:
            break
        seen += chunk
    return seen


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="needs a pseudo-terminal (pty), not available here")
@pytest.mark.parametrize(("mode", "wait_for", "type_first"), [("idle", b"you> ", None), ("slow", b"MODEL-CALL-STARTED", "find a bolt\n")])
def test_ctrl_c_ends_the_session_at_once_with_exit_code_0(tmp_path, mode, wait_for, type_first):
    """Ctrl-C at the prompt (blocked in input()) or during a model call exits 0, no traceback, no extra input."""
    script = tmp_path / "run_chat.py"
    script.write_text(textwrap.dedent(RUNNER).format(root=str(REPO_ROOT)), encoding="utf-8")
    master, slave = os.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-I", str(script), mode], stdin=slave, stdout=slave, stderr=slave, close_fds=True,
        cwd=tmp_path, preexec_fn=_as_from_a_terminal,
    )
    os.close(slave)
    try:
        # Ctrl-C is sent only once the child is blocked at the prompt (idle) or inside the model call
        # (slow), so a slow start can never be mistaken for "still running after Ctrl-C".
        output = _read_until(master, b"you> ", STARTUP_SECONDS)
        if type_first:
            os.write(master, type_first.encode())
            output += _read_until(master, wait_for, TURN_SECONDS)
        _wait_until_blocked(proc.pid, TURN_SECONDS)
        proc.send_signal(signal.SIGINT)  # what the terminal sends on Ctrl-C
        try:
            code = proc.wait(timeout=EXIT_SECONDS)  # no further input is sent
        except subprocess.TimeoutExpired:
            pytest.fail(f"still running {EXIT_SECONDS}s after Ctrl-C ({mode}); output so far: {output!r}")
        try:
            while True:
                chunk = os.read(master, 4096) if select.select([master], [], [], 0.2)[0] else b""
                if not chunk:
                    break
                output += chunk
        except OSError:
            pass
        assert code == 0, output
        assert b"Traceback" not in output
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)


def test_main_leaves_the_sigint_handler_as_it_found_it(search):
    before = signal.getsignal(signal.SIGINT)

    run_main([], ["hi"], [AIMessage("Hello.")], search)

    assert signal.getsignal(signal.SIGINT) is before
