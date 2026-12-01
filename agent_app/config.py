"""Chat model construction from LLM_API_KEY, LLM_MODEL and LLM_BASE_URL (loaded from .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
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
    """A `ChatOpenAI` client for an OpenAI-compatible endpoint (OpenRouter by default).

    Loads `dotenv_path` first (variables already set in the environment win); pass `None` to skip
    loading any file. Building the client makes no network call.
    """
    if dotenv_path is not None:
        load_dotenv(dotenv_path, override=False)
    api_key = _require("LLM_API_KEY", "your API key")
    model = _require("LLM_MODEL", "a tool-capable model id")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=_setting("LLM_BASE_URL") or DEFAULT_BASE_URL,
        temperature=0,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )
