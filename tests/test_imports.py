"""Pinned versions and the import paths every later task relies on.

Proven import paths (langchain==1.0.4, langgraph==1.0.3):
    from langchain.agents import AgentState, create_agent
    from langchain.agents.middleware import ModelRequest, wrap_model_call
    from langchain.tools import InjectedState, InjectedToolCallId
    from langchain.messages import ToolMessage
    from langgraph.types import Command
    from langgraph.checkpoint.memory import InMemorySaver
    from langchain_openai import ChatOpenAI
"""

from importlib.metadata import version


def test_pinned_versions_and_core_imports():
    assert version("langchain") == "1.0.4"
    assert version("langgraph") == "1.0.3"

    from langchain.agents import AgentState, create_agent
    from langchain.agents.middleware import ModelRequest, wrap_model_call
    from langchain.messages import ToolMessage
    from langchain.tools import InjectedState, InjectedToolCallId
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    for symbol in (
        AgentState,
        create_agent,
        ModelRequest,
        wrap_model_call,
        ToolMessage,
        InjectedState,
        InjectedToolCallId,
        ChatOpenAI,
        InMemorySaver,
        Command,
    ):
        assert symbol is not None
