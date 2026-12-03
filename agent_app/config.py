"""Chat model construction from LLM_PROVIDER, LLM_API_KEY, LLM_MODEL and LLM_BASE_URL (from .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_MAX_TOKENS = 16000
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 2


class ConfigError(RuntimeError):
    """A required setting is missing. The message names the variable, never its value."""


def _setting(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _require(name: str, what: str) -> str:
    value = _setting(name)
    if not value:
        raise ConfigError(
            f"{name} is not set. Copy .env.example to .env and set {name} in .env ({what})."
        )
    return value


def make_model(*, dotenv_path: str | os.PathLike | None = ENV_FILE) -> BaseChatModel:
    """The chat model for LLM_PROVIDER: "openai" (the default) is a `ChatOpenAI` client for an
    OpenAI-compatible endpoint (OpenRouter unless LLM_BASE_URL says otherwise); "anthropic" is a
    `ChatAnthropic` client for the Claude API, which ignores LLM_BASE_URL.

    Loads `dotenv_path` first (variables already set in the environment win); pass `None` to skip
    loading any file. Building the client makes no network call.
    """
    if dotenv_path is not None:
        load_dotenv(dotenv_path, override=False)
    provider = _setting("LLM_PROVIDER").lower() or "openai"
    if provider not in ("openai", "anthropic"):
        raise ConfigError('LLM_PROVIDER must be "openai", "anthropic" or empty.')
    api_key = _require("LLM_API_KEY", "your API key")
    model = _require("LLM_MODEL", "a tool-capable model id")
    if provider == "anthropic":
        # No temperature: current Claude models reject it. Thinking is off because the state block
        # changes the system prompt between calls, and the API can reject a replayed thinking block
        # after such a change.
        return ChatAnthropic(
            model=model,
            api_key=api_key,
            base_url=ANTHROPIC_BASE_URL,
            thinking={"type": "disabled"},
            max_tokens=ANTHROPIC_MAX_TOKENS,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
        )
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=_setting("LLM_BASE_URL") or DEFAULT_BASE_URL,
        temperature=0,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )
