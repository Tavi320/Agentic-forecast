"""Shared LLM configuration and client construction."""

import os
import logging
from typing import Any, Dict, Optional, Tuple

from config.default_config import LLM_CONFIG


logger = logging.getLogger(__name__)


_PROVIDER_ENV_VARS = {
    "openai": {
        "api_key": ("OPENAI_API_KEY",),
        "api_base": ("OPENAI_API_BASE",),
    },
    "zhipu": {
        "api_key": ("ZAI_API_KEY", "ZHIPUAI_API_KEY"),
        "api_base": ("ZAI_API_BASE", "ZHIPUAI_API_BASE"),
    },
}


def _first_env(names: Tuple[str, ...]) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return None


def resolve_llm_settings(
    config: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve provider settings without exposing the API key in logs."""
    config = config or {}
    provider = str(
        config.get("llm_provider") or os.getenv("LLM_PROVIDER") or "zhipu"
    ).lower()
    if provider not in _PROVIDER_ENV_VARS:
        supported = ", ".join(sorted(_PROVIDER_ENV_VARS))
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. Choose one of: {supported}"
        )

    provider_config = LLM_CONFIG[provider]
    env_names = _PROVIDER_ENV_VARS[provider]
    api_key = _first_env(env_names["api_key"])
    if not api_key:
        expected = " or ".join(env_names["api_key"])
        raise RuntimeError(
            f"Missing API key for provider '{provider}'. Set {expected}."
        )

    api_base = (
        _first_env(env_names["api_base"])
        or str(provider_config["api_base"])
    ).rstrip("/")
    # Environment variables are the runtime override. This prevents a stale
    # model argument/default from silently winning over `export LLM_MODEL=...`.
    selected_model = (
        os.getenv("LLM_MODEL")
        or config.get("llm_model")
        or model
        or provider_config["model"]
    )

    return {
        "provider": provider,
        "model": selected_model,
        "api_key": api_key,
        "base_url": api_base,
        "temperature": config.get(
            "llm_temperature", provider_config.get("temperature", 0.1)
        ),
        "max_tokens": config.get(
            "llm_max_tokens", provider_config.get("max_tokens", 4000)
        ),
        "timeout": config.get("llm_timeout", 120),
        "max_retries": config.get("llm_max_retries", 2),
    }


def create_chat_model(
    model: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
):
    """Create a Chat Completions client for OpenAI-compatible providers."""
    from langchain_openai import ChatOpenAI

    settings = resolve_llm_settings(config=config, model=model)
    logger.info(
        "Creating LLM client: provider=%s, model=%s, base_url=%s",
        settings["provider"],
        settings["model"],
        settings["base_url"],
    )
    return ChatOpenAI(
        model=settings["model"],
        api_key=settings["api_key"],
        base_url=settings["base_url"],
        temperature=settings["temperature"],
        max_tokens=settings["max_tokens"],
        timeout=settings["timeout"],
        max_retries=settings["max_retries"],
    )
