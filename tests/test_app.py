"""The Streamlit UI (`app.py`), driven by Streamlit's own test harness (`AppTest`), no browser.

The model is a `ScriptedChatModel` and the search a per-query stub over the real catalog, both
put in through `app.make_model` and `app.make_search`. Nothing here reads `.env`, calls the
network or loads the embedding model.
"""
from __future__ import annotations

import asyncio
import functools
import threading
from pathlib import Path

import httpx
import openai
import pytest
from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

import app
from agent_app import config, ui_helpers
from agent_app.agent import build_agent
from agent_app.cli import run_turn
from agent_app.search import Decision, Hit
from agent_app.services import Catalog
from tests.scripted_model import ScriptedChatModel

APP_FILE = Path(__file__).resolve().parent.parent / "app.py"
SCRIPT = "import app\napp.main()\n"  # runs app.main with the test's patched factories
TIMEOUT = 30
PLACEHOLDER_KEY = "placeholder-not-a-real-key"


class StubSearch:
    """A fixed Decision per query over the real catalog; any other query gives no_results."""

    def __init__(self, decisions: dict[str, Decision]) -> None:
        self.catalog = Catalog()
        self.decisions = decisions

    def decide(self, query: str, category: str | None = None) -> Decision:
        return self.decisions.get(query, Decision("no_results", []))


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture(autouse=True)
def fresh_agent():
    """`st.cache_resource` is process-wide: each test gets its own agent (the loop is shared)."""
    app.shared_agent.clear()
    yield
    app.shared_agent.clear()


@pytest.fixture
def scripted(monkeypatch):
    """Patch the app's model and search; returns a function taking the model's replies."""

    def install(replies, decisions=None):
        model = ScriptedChatModel(replies)
        monkeypatch.setattr(app, "make_model", lambda: model)
        monkeypatch.setattr(app, "make_search", lambda: StubSearch(decisions or {}))
        return model

    return install


def start() -> AppTest:
    at = AppTest.from_string(SCRIPT, default_timeout=TIMEOUT).run()
    assert not at.exception
    return at


def send(at: AppTest, text: str) -> AppTest:
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    return at


def chat(at: AppTest) -> list[tuple[str, str]]:
    return [(message.name, message.markdown[0].value) for message in at.chat_message]


def shortlist_panel(at: AppTest) -> tuple[list[dict], list[str]]:
    rows = at.sidebar.dataframe[0].value.to_dict("records") if at.sidebar.dataframe else []
    return rows, [element.value for element in at.sidebar.markdown]


def no_env(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------- the loop helper


def test_agent_loop_runs_calls_from_two_threads_on_one_loop():
    runner = app.AgentLoop()
    shared: dict = {}

    async def first_call():
        shared["event"] = asyncio.Event()  # bound to the loop it is first used on
        shared["event"].set()
        await shared["event"].wait()
        return asyncio.get_running_loop()

    async def second_call():
        await shared["event"].wait()  # fails if this ran on another loop
        return asyncio.get_running_loop()

    results = []
    try:
        for coro_fn in (first_call, second_call):
            worker = threading.Thread(target=lambda fn=coro_fn: results.append(runner.run(fn())))
            worker.start()
            worker.join(timeout=TIMEOUT)
    finally:
        runner.close()

    assert results == [runner.loop, runner.loop]
    assert not runner.thread.is_alive() and runner.loop.is_closed()


def test_agent_loop_passes_exceptions_to_the_caller():
    runner = app.AgentLoop()

    async def boom():
        raise ValueError("inside the loop")

    try:
        with pytest.raises(ValueError, match="inside the loop"):
            runner.run(boom())
        async def ok():
            return "still running"
        assert runner.run(ok()) == "still running"
    finally:
        runner.close()


# ---------------------------------------------------------------- setup errors


def test_missing_key_shows_the_setup_hint_and_no_chat_input(monkeypatch):
    no_env(monkeypatch)
    monkeypatch.setattr(app, "make_model", functools.partial(config.make_model, dotenv_path=None))

    at = AppTest.from_string(SCRIPT, default_timeout=TIMEOUT).run()

    assert not at.exception
    assert [error.value for error in at.error] == [
        "LLM_API_KEY is not set. Copy .env.example to .env and set LLM_API_KEY in .env (your API key)."
    ]
    assert len(at.chat_input) == 0
    assert len(at.chat_message) == 0


def test_the_app_file_itself_shows_the_setup_hint_without_a_key(monkeypatch):
    """`streamlit run app.py` path: the real file and the real make_model, with .env loading off."""
    no_env(monkeypatch)
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: False)

    at = AppTest.from_file(str(APP_FILE), default_timeout=TIMEOUT).run()

    assert not at.exception
    assert len(at.error) == 1 and "LLM_API_KEY is not set" in at.error[0].value
    assert len(at.chat_input) == 0


# ---------------------------------------------------------------- the chat panel


def test_typed_message_gets_the_assistant_reply(scripted):
    model = scripted([AIMessage("Hello. Which product are you looking for?")])
    at = start()
    assert shortlist_panel(at) == ([], [ui_helpers.EMPTY_SHORTLIST])

    send(at, "hi")

    assert chat(at) == [("user", "hi"), ("assistant", "Hello. Which product are you looking for?")]
    assert isinstance(model.seen[-1][-1], HumanMessage) and model.seen[-1][-1].content == "hi"


def test_clarification_buttons_send_an_ordinary_message_and_the_shortlist_updates(scripted):
    model = scripted(
        [
            tool_call("search_products", {"query": "hex bolt m12", "quantity": 5}, "s1"),
            AIMessage("Which one did you mean? P-0001 or P-0002."),
            tool_call("get_product_details", {"product_id": "P-0002"}, "d1"),
            tool_call("add_to_shortlist", {"items": [{"product_id": "P-0002", "quantity": 5}]}, "a1"),
            AIMessage("Added 5 x Hex Bolt M12 x 50mm HD."),
        ],
        {"hex bolt m12": Decision("needs_clarification", [Hit("P-0001", 0.6, 0.0, 0.0, False),
                                                           Hit("P-0002", 0.58, 0.0, 0.0, False)])},
    )
    at = start()
    send(at, "add 5 hex bolt m12")

    labels = [button.label for button in at.main.button]
    assert labels == ["P-0001: Hex Bolt M12 x 50mm, 1.85 MYR per PCS", "P-0002: Hex Bolt M12 x 50mm HD, 2.65 MYR per PCS"]

    at.main.button[1].click().run()
    assert not at.exception

    human = [m for m in model.seen[-1] if isinstance(m, HumanMessage)]
    assert [m.content for m in human] == ["add 5 hex bolt m12", 'I choose P-0002 for "hex bolt m12"']
    assert chat(at)[-2:] == [("user", 'I choose P-0002 for "hex bolt m12"'),
                             ("assistant", "Added 5 x Hex Bolt M12 x 50mm HD.")]
    assert len(at.main.button) == 0  # the earlier turn's choices are no longer clickable
    rows, text = shortlist_panel(at)
    assert rows == [{"id": "P-0002", "name": "Hex Bolt M12 x 50mm HD", "quantity": 5,
                     "unit price": "2.65 MYR", "line total": "13.25 MYR"}]
    assert text == ["Total: 13.25 MYR"]


def test_choices_are_replaced_by_the_next_turn(scripted):
    scripted(
        [
            tool_call("search_products", {"query": "hex bolt m12"}, "s1"),
            AIMessage("Which one did you mean?"),
            AIMessage("Sure, ask me anything."),
        ],
        {"hex bolt m12": Decision("needs_clarification", [Hit("P-0001", 0.6, 0.0, 0.0, False),
                                                           Hit("P-0002", 0.58, 0.0, 0.0, False)])},
    )
    at = start()
    send(at, "hex bolt m12")
    assert len(at.main.button) == 2

    send(at, "never mind")

    assert len(at.main.button) == 0


def calls(*specs: tuple[str, dict, str]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": i} for n, a, i in specs])


def ambiguous(*product_ids: str) -> Decision:
    return Decision("needs_clarification", [Hit(pid, 0.5, 0.0, 0.0, False) for pid in product_ids])


def button_ids(at: AppTest) -> list[str]:
    return [button.label.split(":")[0] for button in at.main.button]


def test_batch_turn_shows_buttons_for_the_unresolved_item_after_the_add(scripted):
    scripted(
        [
            calls(("search_products", {"query": "hex bolt m12 50", "quantity": 3}, "s1"),
                  ("search_products", {"query": "hex bolt m10", "quantity": 2}, "s2")),
            tool_call("add_to_shortlist", {"items": [{"product_id": "P-0001", "quantity": 3}]}, "a1"),
            AIMessage("Added 3 x P-0001. Which hex bolt m10 did you mean?"),
        ],
        {"hex bolt m12 50": Decision("selected", [Hit("P-0001", 0.9, 0.0, 0.0, False)]),
         "hex bolt m10": ambiguous("P-0003", "P-0004")},
    )
    at = start()

    send(at, "add 3 hex bolt m12 50 and 2 hex bolt m10")

    assert button_ids(at) == ["P-0003", "P-0004"]
    assert "hex bolt m10" in at.chat_message[-1].markdown[1].value
    rows, text = shortlist_panel(at)
    assert [(row["id"], row["quantity"]) for row in rows] == [("P-0001", 3)]
    assert text == ["Total: 5.55 MYR"]


def test_two_clarifications_in_one_turn_get_one_group_each(scripted):
    model = scripted(
        [
            calls(("search_products", {"query": "hex bolt m12"}, "s1"),
                  ("search_products", {"query": "hex bolt m10"}, "s2")),
            AIMessage("Both need a choice."),
            AIMessage("Noted."),
        ],
        {"hex bolt m12": ambiguous("P-0001", "P-0002"), "hex bolt m10": ambiguous("P-0003", "P-0001")},
    )
    at = start()

    send(at, "hex bolt m12 and hex bolt m10")

    assert button_ids(at) == ["P-0001", "P-0002", "P-0003", "P-0001"]  # P-0001 twice, distinct keys
    headings = [element.value for element in at.chat_message[-1].markdown[1:]]
    assert len(headings) == 2 and "hex bolt m12" in headings[0] and "hex bolt m10" in headings[1]

    at.main.button[3].click().run()  # P-0001 in the second group
    assert not at.exception

    # the click says which item it answers: P-0001 is offered in both groups
    assert isinstance(model.seen[-1][-1], HumanMessage)
    assert model.seen[-1][-1].content == 'I choose P-0001 for "hex bolt m10"'
    assert chat(at)[-1] == ("assistant", "Noted.")
    assert len(at.main.button) == 0


def expected_reply_for(error: Exception) -> str:
    """What `run_turn` itself returns when the model raises `error` (the line the UI must show)."""
    agent = build_agent(ScriptedChatModel([error]), checkpointer=InMemorySaver(),
                        catalog=Catalog(), search=StubSearch({}))
    return asyncio.run(run_turn(agent, "expected", "hi"))


def test_model_error_shows_one_friendly_line_and_the_next_message_works(scripted, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", PLACEHOLDER_KEY)
    error = openai.RateLimitError(f"limited {PLACEHOLDER_KEY}", body=None,
                                  response=httpx.Response(429, request=httpx.Request("POST", "http://x")))
    scripted([error, AIMessage("Back again.")])
    at = start()

    send(at, "hi")
    friendly = chat(at)[-1]
    assert friendly == ("assistant", expected_reply_for(error))
    assert "rate limit" in friendly[1].lower() and "\n" not in friendly[1]

    send(at, "hi again")
    assert chat(at)[-1] == ("assistant", "Back again.")
    rendered = " ".join(text for _, text in chat(at))
    assert PLACEHOLDER_KEY not in rendered and "limited" not in rendered


def test_new_session_starts_a_fresh_thread_and_clears_the_history(scripted):
    scripted([
        tool_call("add_to_shortlist", {"items": [{"product_id": "P-0001", "quantity": 3}]}, "a1"),
        AIMessage("Added 3."),
    ])
    at = start()
    send(at, "add 3 of P-0001")
    first_thread = at.session_state["thread_id"]
    assert shortlist_panel(at)[1] == ["Total: 5.55 MYR"]

    at.sidebar.button[0].click().run()

    assert not at.exception
    assert at.session_state["thread_id"] != first_thread
    assert chat(at) == []
    assert shortlist_panel(at) == ([], [ui_helpers.EMPTY_SHORTLIST])


# ---------------------------------------------------------------- the catalog browser


def catalog_table(at: AppTest) -> list[dict]:
    return at.expander[0].dataframe[0].value.to_dict("records")


def test_catalog_browser_filters_by_category_without_touching_the_agent(scripted):
    model = scripted([])  # any model call would fail loudly: the script is empty
    products = Catalog().all()
    at = start()

    assert at.expander[0].label == f"Browse the catalog ({len(products)} products)"
    assert at.selectbox[0].options == [ui_helpers.ALL_CATEGORIES, *sorted({p["category"] for p in products})]
    assert len(catalog_table(at)) == 63
    assert "name, code or id" in at.expander[0].caption[0].value

    at.selectbox[0].select("Fasteners").run()
    assert not at.exception
    fasteners = catalog_table(at)
    assert len(fasteners) == sum(p["category"] == "Fasteners" for p in products)
    assert {row["category"] for row in fasteners} == {"Fasteners"}

    at.selectbox[0].select("Cables & Wiring").run()
    assert {row["category"] for row in catalog_table(at)} == {"Cables & Wiring"}

    assert model.seen == []
    assert chat(at) == []
    assert shortlist_panel(at) == ([], [ui_helpers.EMPTY_SHORTLIST])
    assert at.session_state["choice_groups"] == []


def test_catalog_browser_renders_when_the_key_is_missing(monkeypatch):
    no_env(monkeypatch)
    monkeypatch.setattr(app, "make_model", functools.partial(config.make_model, dotenv_path=None))

    at = AppTest.from_string(SCRIPT, default_timeout=TIMEOUT).run()

    assert not at.exception
    assert len(at.error) == 1 and "LLM_API_KEY is not set" in at.error[0].value
    assert len(at.chat_input) == 0
    assert len(catalog_table(at)) == 63
    at.selectbox[0].select("Fasteners").run()
    assert not at.exception
    assert {row["category"] for row in catalog_table(at)} == {"Fasteners"}
