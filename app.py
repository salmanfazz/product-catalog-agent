"""Streamlit UI over the catalog agent: `.venv/bin/streamlit run app.py`.

A chat panel and a shortlist side panel, as a thin layer over the same agent as the terminal loop.
Every message, typed or a click on a clarification choice ('I choose <id> for "<query>"', or
"I choose <id>" when the query is unknown), goes to the agent
through `agent_app.cli.run_turn`. The side panel reads the shortlist from the agent's state for
this session's thread; the UI keeps no copy of it.
"""
from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import Coroutine
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from agent_app.agent import build_agent
from agent_app.cli import run_turn, thread_messages
from agent_app.config import ConfigError, make_model
from agent_app.search import HybridSearch
from agent_app.services import Catalog
from agent_app.ui_helpers import (
    ALL_CATEGORIES,
    catalog_categories,
    catalog_rows,
    choice_label,
    choice_message,
    clarification_groups,
    reply_markdown,
    shortlist_rows,
    shortlist_totals_text,
)


class AgentLoop:
    """One event loop running in a daemon thread; every agent call is run on it.

    Streamlit reruns the script on each interaction. One `asyncio.run` per call would close its
    loop afterwards, and the model's async HTTP client, reused across calls, would then fail.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="agent-loop", daemon=True)
        self.thread.start()

    def run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Run `coro` on the loop and wait for its result. Safe to call from any thread."""
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()


@st.cache_resource(show_spinner=False)
def shared_catalog() -> Catalog:
    """The one catalog per server: the agent's search and the catalog browser both read it."""
    return Catalog()


def make_search() -> HybridSearch:
    """The agent's search: the real catalog and hybrid search (tests replace this)."""
    return HybridSearch(shared_catalog())


@st.cache_data(show_spinner=False)
def catalog_table(category: str) -> list[dict]:
    """The browser's rows for one category (static data, built once per category)."""
    return catalog_rows(shared_catalog().all(), category)


def catalog_browser() -> None:
    """Read-only: it reads the catalog, never the agent, so it costs no model call."""
    everything = catalog_table(ALL_CATEGORIES)
    with st.expander(f"Browse the catalog ({len(everything)} products)"):
        options = [ALL_CATEGORIES, *catalog_categories(everything)]
        category = st.selectbox("Category", options, key="catalog_category")
        st.dataframe(catalog_table(category), hide_index=True)
        st.caption("To see a product's details or add it, type its name, code or id in the chat.")


@st.cache_resource(show_spinner=False)
def shared_loop() -> AgentLoop:
    return AgentLoop()


@st.cache_resource(show_spinner=False)
def shared_agent() -> Any:
    """One agent (and in-memory checkpointer) per server. A ConfigError is raised, not cached."""
    model = make_model()
    search = make_search()
    return build_agent(model, checkpointer=InMemorySaver(), catalog=search.catalog, search=search)


def new_session() -> None:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.history = []  # [{"role": "user" | "assistant", "content": str}]
    st.session_state.choice_groups = []  # the latest turn's clarifications: [{"heading", "query", "choices"}]


def queue_message(text: str) -> None:
    st.session_state.queued = text


def show(text: str) -> None:
    st.markdown(reply_markdown(text))  # keeps the reply's line breaks; shows "$" literally


def take_turn(agent: Any, loop: AgentLoop, text: str) -> None:
    """Send `text` through the agent and record the reply and the turn's clarification choices."""
    state = st.session_state
    before = len(loop.run(thread_messages(agent, state.thread_id)))
    reply = loop.run(run_turn(agent, state.thread_id, text))
    turn = loop.run(thread_messages(agent, state.thread_id))[before:]
    state.choice_groups = clarification_groups(turn)
    state.history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]


def shortlist_panel(agent: Any, loop: AgentLoop) -> None:
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    values = loop.run(agent.aget_state(config)).values
    st.header("Shortlist")
    rows = shortlist_rows(values)
    if rows:
        st.dataframe(rows, hide_index=True)
    st.markdown(shortlist_totals_text(values))
    st.button("New session", on_click=new_session)


def main() -> None:
    st.title("Product catalog assistant")
    catalog_browser()  # above the setup hint, so it works without a key
    try:
        agent = shared_agent()
    except ConfigError as exc:
        st.error(str(exc))  # names the missing setting, never a value
        st.stop()
    loop = shared_loop()
    if "thread_id" not in st.session_state:
        new_session()
    state = st.session_state

    text = st.chat_input("Ask about a product") or state.pop("queued", None)
    if text:
        state.choice_groups = []  # the previous turn's choices are not clickable once a message is sent

    with st.sidebar:
        shortlist_panel(agent, loop)

    for index, message in enumerate(state.history):
        with st.chat_message(message["role"]):
            show(message["content"])
            if index == len(state.history) - 1:
                for group_index, group in enumerate(state.choice_groups):
                    show(group["heading"])
                    for choice in group["choices"]:
                        st.button(choice_label(choice), key=f"choice-{index}-{group_index}-{choice['id']}",
                                  on_click=queue_message, args=(choice_message(choice["id"], group.get("query")),))

    if text:
        with st.chat_message("user"):
            show(text)
        with st.spinner("Thinking..."):
            take_turn(agent, loop, text)
        st.rerun()


if __name__ == "__main__":
    main()
