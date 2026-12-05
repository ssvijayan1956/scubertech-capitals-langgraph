"""
scubertech_config.py - Configuration & LLM factory for Scubertech Capitals.

Supports both Streamlit Cloud (`st.secrets`) and local development (`.env`).
Automatically picks Groq when GROQ_API_KEY is available, or DeepSeek when
DEEPSEEK_API_KEY is available, and lets the UI switch between available providers.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_AUTO_LIMIT_INR = 500_000


def _read_streamlit_secret(key: str) -> str:
    """Safely read a secret from st.secrets (top-level or [api_keys] section)."""
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
        if "api_keys" in st.secrets and key in st.secrets["api_keys"]:
            return str(st.secrets["api_keys"][key]).strip()
    except Exception:
        pass
    return ""


def get_config_value(key: str, default: str = "") -> str:
    """Resolve config value from st.secrets first, then environment/.env."""
    secret_val = _read_streamlit_secret(key)
    if secret_val:
        return secret_val
    env_val = os.getenv(key, "").strip()
    return env_val if env_val else default


def get_api_key(provider: str, session_override: Optional[str] = None) -> str:
    """Return API key for 'Groq' or 'DeepSeek'."""
    if session_override and session_override.strip():
        return session_override.strip()
    env_name = "GROQ_API_KEY" if provider == "Groq" else "DEEPSEEK_API_KEY"
    return get_config_value(env_name, "")


def get_available_providers(
    groq_override: Optional[str] = None,
    deepseek_override: Optional[str] = None,
) -> list[str]:
    """Return list of configured LLM providers."""
    available: list[str] = []
    if get_api_key("Groq", groq_override):
        available.append("Groq")
    if get_api_key("DeepSeek", deepseek_override):
        available.append("DeepSeek")
    return available


def get_default_provider(
    groq_override: Optional[str] = None,
    deepseek_override: Optional[str] = None,
) -> str:
    """Return preferred configured provider ('Groq', 'DeepSeek', or 'none')."""
    providers = get_available_providers(groq_override, deepseek_override)
    return providers[0] if providers else "none"


def get_auto_approval_limit() -> int:
    """Return INR threshold above which human Investment Committee approval is required."""
    raw = get_config_value("AUTO_APPROVAL_LIMIT_INR", str(DEFAULT_AUTO_LIMIT_INR))
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_AUTO_LIMIT_INR


def get_llm(
    provider: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 600,
    api_key_override: Optional[str] = None,
):
    """Instantiate ChatGroq or ChatDeepSeek using st.secrets / .env / session key."""
    chosen = provider or get_default_provider()
    if chosen == "Groq":
        from langchain_groq import ChatGroq

        key = get_api_key("Groq", api_key_override)
        if not key:
            raise ValueError("GROQ_API_KEY is not configured.")
        os.environ["GROQ_API_KEY"] = key
        model_name = get_config_value("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        return ChatGroq(
            model=model_name,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )

    if chosen == "DeepSeek":
        from langchain_deepseek import ChatDeepSeek

        key = get_api_key("DeepSeek", api_key_override)
        if not key:
            raise ValueError("DEEPSEEK_API_KEY is not configured.")
        os.environ["DEEPSEEK_API_KEY"] = key
        model_name = get_config_value("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        return ChatDeepSeek(
            model=model_name,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=4,
        )

    raise ValueError(
        "No LLM API key found. Configure GROQ_API_KEY or DEEPSEEK_API_KEY in "
        "Streamlit secrets (.streamlit/secrets.toml) or .env."
    )
