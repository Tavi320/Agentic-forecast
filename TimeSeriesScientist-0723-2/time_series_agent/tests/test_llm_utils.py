import os
import unittest
from unittest.mock import patch

from utils.llm_utils import resolve_llm_settings


class ResolveLLMSettingsTests(unittest.TestCase):
    def test_zhipu_defaults(self):
        with patch.dict(os.environ, {"ZAI_API_KEY": "test-key"}, clear=True):
            settings = resolve_llm_settings({"llm_provider": "zhipu"})

        self.assertEqual(settings["provider"], "zhipu")
        self.assertEqual(settings["model"], "glm-4.7-flash")
        self.assertEqual(
            settings["base_url"], "https://open.bigmodel.cn/api/paas/v4"
        )

    def test_openai_relay_overrides(self):
        env = {
            "OPENAI_API_KEY": "relay-key",
            "OPENAI_API_BASE": "https://relay.example/v1/",
        }
        config = {"llm_provider": "openai", "llm_model": "relay-model"}
        with patch.dict(os.environ, env, clear=True):
            settings = resolve_llm_settings(config)

        self.assertEqual(settings["model"], "relay-model")
        self.assertEqual(settings["base_url"], "https://relay.example/v1")

    def test_environment_model_overrides_stale_argument(self):
        env = {"ZAI_API_KEY": "test-key", "LLM_MODEL": "runtime-model"}
        config = {"llm_provider": "zhipu", "llm_model": "config-model"}
        with patch.dict(os.environ, env, clear=True):
            settings = resolve_llm_settings(config, model="argument-model")

        self.assertEqual(settings["model"], "runtime-model")

    def test_missing_provider_key_has_actionable_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ZAI_API_KEY"):
                resolve_llm_settings({"llm_provider": "zhipu"})

    def test_non_compatible_provider_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "openai, zhipu"):
            resolve_llm_settings({"llm_provider": "google"})


if __name__ == "__main__":
    unittest.main()
