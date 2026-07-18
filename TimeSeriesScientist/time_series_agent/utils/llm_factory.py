"""LLM provider construction shared by all workflow agents."""

import os
from typing import Any, Dict

from langchain_openai import ChatOpenAI


ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"


def get_api_key_env_name(provider: str) -> str:
    """Return the environment variable required by a configured provider."""
    normalized_provider = provider.lower()
    if normalized_provider == "zhipu":
        return "ZHIPUAI_API_KEY"
    if normalized_provider == "openai":
        return "OPENAI_API_KEY"
    raise ValueError(f"Unsupported LLM provider: {provider}")


def create_chat_model(model: str, config: Dict[str, Any]) -> ChatOpenAI:
    """Create a ChatOpenAI-compatible model for OpenAI or Zhipu."""
    config = config or {}
    provider = str(config.get("llm_provider", "zhipu")).lower()
    api_key_env = get_api_key_env_name(provider)
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise ValueError(f"{api_key_env} is required for provider '{provider}'.")

    kwargs: Dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "temperature": config.get("llm_temperature", 0.1),
        "max_tokens": config.get("llm_max_tokens", 4000),
        "timeout": config.get("llm_timeout", 90),
        "max_retries": config.get("llm_max_retries", 1),
    }
    if provider == "zhipu":
        kwargs["base_url"] = config.get("llm_api_base", ZHIPU_BASE_URL)

    return ChatOpenAI(**kwargs)
