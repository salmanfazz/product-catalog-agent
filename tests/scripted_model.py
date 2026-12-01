"""A deterministic chat model for driving the real create_agent graph in tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, PrivateAttr


class ScriptedChatModel(BaseChatModel):
    """Replays `replies` in order, one per model call.

    A reply may also be an exception instance: it is raised when its turn comes (after the
    call is recorded in `.seen`), for tests of a model that fails.

    Every message list the model receives is recorded in `.seen` (the system
    message, when present, is first). `bind_tools` returns the model itself, so
    `create_agent` can bind tools to it. Runs out loudly when the script is
    exhausted.
    """

    replies: list[Any]  # AIMessage, or an exception instance to raise
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    _cursor: int = PrivateAttr(default=0)

    def __init__(self, replies: Sequence[AIMessage | BaseException], **kwargs: Any) -> None:
        super().__init__(replies=list(replies), **kwargs)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        if self._cursor >= len(self.replies):
            raise AssertionError(
                f"ScriptedChatModel ran out of replies after {len(self.replies)} call(s)"
            )
        reply = self.replies[self._cursor]
        self._cursor += 1
        if isinstance(reply, BaseException):
            raise reply
        reply = reply.model_copy(deep=True)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, **kwargs)
