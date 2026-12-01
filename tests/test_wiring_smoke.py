"""Smoke tests proving how the pinned create_agent / LangGraph APIs behave.

Toy tools and a scripted model only; no catalog, no network. Every agent run
goes through the real create_agent graph with `ainvoke`.

Injected params must be written as `Annotated[str, InjectedToolCallId]` /
`Annotated[dict, InjectedState]`; a bare `tool_call_id: InjectedToolCallId`
fails when the tool's JSON schema is generated.
"""

from dataclasses import dataclass, field
from typing import Annotated

import pytest
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelRequest, wrap_model_call
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import InjectedState, InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from tests.scripted_model import ScriptedChatModel


# --- toy state -------------------------------------------------------------


def sum_counts(existing: dict[str, int] | None, update: dict[str, int] | None) -> dict[str, int]:
    merged = dict(existing or {})
    for key, qty in (update or {}).items():
        merged[key] = merged.get(key, 0) + qty
    return merged


@dataclass
class Replace:
    items: list = field(default_factory=list)


def extend_or_replace(existing: list | None, update: list | Replace | None) -> list:
    if isinstance(update, Replace):
        return list(update.items)
    return list(existing or []) + list(update or [])


class ToyState(AgentState):
    counts: Annotated[dict[str, int], sum_counts]
    items: Annotated[list, extend_or_replace]
    selected: str | None


def build_toy_tools() -> list:
    @tool
    async def add_count(
        name: str, qty: int, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command:
        """Add qty of name to the counts."""
        return Command(
            update={
                "counts": {name: qty},
                "messages": [ToolMessage(content=f"added {qty} {name}", tool_call_id=tool_call_id)],
            }
        )

    @tool
    async def select(name: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Select a product by name."""
        return Command(
            update={
                "selected": name,
                "messages": [ToolMessage(content=f"selected {name}", tool_call_id=tool_call_id)],
            }
        )

    @tool
    def read_selected(state: Annotated[dict, InjectedState]) -> str:
        """Report the currently selected product."""
        return f"current={state.get('selected')}"

    @tool
    async def set_items(
        items: list[str], replace: bool, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> Command:
        """Append items, or replace the whole list when replace is true."""
        return Command(
            update={
                "items": Replace(items) if replace else items,
                "messages": [ToolMessage(content="ok", tool_call_id=tool_call_id)],
            }
        )

    return [add_count, select, read_selected, set_items]


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def toy_agent(model, **kwargs):
    return create_agent(
        model, tools=build_toy_tools(), state_schema=ToyState, system_prompt="BASE", **kwargs
    )


# --- tests -----------------------------------------------------------------


async def test_custom_state_schema_with_reducer_field():
    model = ScriptedChatModel([call("add_count", {"name": "apple", "qty": 2}, "c1"), AIMessage("done")])
    agent = toy_agent(model)

    result = await agent.ainvoke(
        {"messages": [HumanMessage("add two apples")], "counts": {"apple": 5, "pear": 1}}
    )

    assert result["counts"] == {"apple": 7, "pear": 1}


async def test_async_tool_returning_command_updates_state():
    model = ScriptedChatModel(
        [
            call("select", {"name": "P-0001"}, "c1"),
            call("read_selected", {}, "c2"),
            AIMessage("done"),
        ]
    )
    agent = toy_agent(model)

    result = await agent.ainvoke({"messages": [HumanMessage("pick P-0001")]})

    assert result["selected"] == "P-0001"
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_messages] == [
        ("c1", "selected P-0001"),
        ("c2", "current=P-0001"),  # InjectedState saw the Command's update
    ]
    # Injected params are hidden from the schema the model sees.
    select_tool, read_tool = build_toy_tools()[1:3]
    assert set(select_tool.tool_call_schema.model_json_schema()["properties"]) == {"name"}
    assert read_tool.tool_call_schema.model_json_schema().get("properties", {}) == {}


async def test_tool_invoked_directly_with_injected_state_and_call_id():
    add_count, _, read_selected, _ = build_toy_tools()

    command = await add_count.ainvoke(
        {"type": "tool_call", "name": "add_count", "id": "t1", "args": {"name": "kiwi", "qty": 3}}
    )
    assert isinstance(command, Command)
    assert command.update["counts"] == {"kiwi": 3}
    assert command.update["messages"][0].tool_call_id == "t1"

    message = await read_selected.ainvoke(
        {"type": "tool_call", "name": "read_selected", "id": "t2", "args": {"state": {"selected": "X"}}}
    )
    assert isinstance(message, ToolMessage)
    assert (message.content, message.tool_call_id) == ("current=X", "t2")

    # A plain-args call works for InjectedState and returns the raw value.
    assert await read_selected.ainvoke({"state": {"selected": "Y"}}) == "current=Y"


async def test_wrap_model_call_edits_system_message_under_ainvoke():
    @wrap_model_call
    async def add_selected_line(request: ModelRequest, handler):
        line = f"Selected: {request.state.get('selected')}"
        return await handler(request.override(system_prompt=f"{request.system_prompt}\n{line}"))

    model = ScriptedChatModel([call("select", {"name": "P-0002"}, "c1"), AIMessage("done")])
    agent = toy_agent(model, middleware=[add_selected_line])

    await agent.ainvoke({"messages": [HumanMessage("pick")]})

    first, second = model.seen
    assert isinstance(first[0], SystemMessage)
    assert first[0].content == "BASE\nSelected: None"
    assert second[0].content == "BASE\nSelected: P-0002"


async def test_sync_wrap_model_call_is_rejected_under_ainvoke():
    @wrap_model_call
    def sync_middleware(request: ModelRequest, handler):
        return handler(request)

    agent = toy_agent(ScriptedChatModel([AIMessage("hi")]), middleware=[sync_middleware])

    with pytest.raises(NotImplementedError, match="awrap_model_call is not available"):
        await agent.ainvoke({"messages": [HumanMessage("hello")]})


async def test_checkpointer_roundtrips_replace_signal():
    saver = InMemorySaver()
    restored = saver.serde.loads_typed(saver.serde.dumps_typed(Replace([{"id": "A", "q": 1}])))
    assert isinstance(restored, Replace) and restored == Replace([{"id": "A", "q": 1}])

    model = ScriptedChatModel(
        [
            call("set_items", {"items": ["a", "b"], "replace": False}, "t1"),
            AIMessage("added"),
            call("set_items", {"items": ["z"], "replace": True}, "t2"),
            AIMessage("replaced"),
        ]
    )
    agent = toy_agent(model, checkpointer=saver)
    config = {"configurable": {"thread_id": "thread-1"}}

    await agent.ainvoke({"messages": [HumanMessage("add a and b")]}, config)
    assert (await agent.aget_state(config)).values["items"] == ["a", "b"]

    await agent.ainvoke({"messages": [HumanMessage("replace with z")]}, config)
    snapshot = await agent.aget_state(config)
    assert snapshot.values["items"] == ["z"]
    assert type(snapshot.values["items"]) is list
    assert len(snapshot.values["messages"]) == 8  # both turns kept on one thread

    # The Replace write itself was persisted and comes back as a Replace.
    persisted = [
        value
        for checkpoint in saver.list(config)
        for _, channel, value in checkpoint.pending_writes or []
        if channel == "items"
    ]
    assert Replace(["z"]) in persisted


async def test_replace_as_first_write_on_fresh_thread():
    model = ScriptedChatModel([call("set_items", {"items": ["only"], "replace": True}, "f1"), AIMessage("ok")])
    agent = toy_agent(model, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "fresh"}}

    await agent.ainvoke({"messages": [HumanMessage("set")]}, config)

    assert (await agent.aget_state(config)).values["items"] == ["only"]
