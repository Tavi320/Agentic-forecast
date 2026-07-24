#!/usr/bin/env python3
"""Send one small request to verify the configured LLM endpoint."""

import sys

from langchain_core.messages import HumanMessage

from config.default_config import DEFAULT_CONFIG
from utils.llm_utils import create_chat_model, resolve_llm_settings


def main() -> int:
    try:
        # Fail fast during diagnostics instead of waiting through the workflow's
        # longer timeout and automatic retries.
        check_config = DEFAULT_CONFIG.copy()
        check_config["llm_timeout"] = 30
        check_config["llm_max_retries"] = 0
        settings = resolve_llm_settings(check_config)
        print(
            "Checking LLM: "
            f"provider={settings['provider']}, "
            f"model={settings['model']}, "
            f"base_url={settings['base_url']}",
            flush=True,
        )
        response = create_chat_model(config=check_config).invoke(
            [HumanMessage(content="只回复 OK")]
        )
    except Exception as exc:
        print(f"LLM check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"LLM check succeeded: {response.content}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
