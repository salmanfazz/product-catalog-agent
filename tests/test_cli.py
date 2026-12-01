"""The terminal chat loop: run_turn, the transcript and main.

Every test drives the real `build_agent` graph with a `ScriptedChatModel` and an in-memory
checkpointer. Search is the real catalog with the fake embedder; there is no network, no API key
and no embedding model, and `main` is given its model and I/O through its test seams, so nothing
here reads the real `.env`.
"""
from __future__ import annotations

import json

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
        (RuntimeError(f"boom with {KEY} inside"), "unexpected error (runtimeerror)"),
    ],
)
async def test_run_turn_converts_model_exception_to_message(search, monkeypatch, error, word):
    monkeypatch.setenv("LLM_API_KEY", KEY)
    agent, _ = make_agent([error], search)

    message = await cli.run_turn(agent, "t1", "hi")

    assert word in message.lower()
    assert "\n" not in message and message.strip()
    assert KEY not in message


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
