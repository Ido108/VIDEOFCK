import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from utils.claude import EFFORTS, MODELS, generate_claude_narration


class ClaudeNarrationTests(unittest.TestCase):
    def test_adaptive_effort_and_text_after_thinking(self):
        client = Mock()
        client.messages.create.return_value = SimpleNamespace(content=[
            SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="script")])
        messages = [{"role": "user", "content": [{"type": "image"}]}]
        for choice, model in MODELS.items():
            for level in EFFORTS:
                self.assertEqual(generate_claude_narration(client, choice, messages, level, 140000), "script")
                client.messages.create.assert_called_with(model=model, messages=messages, max_tokens=128000,
                    extra_body={"thinking": {"type": "adaptive"}, "output_config": {"effort": level}})
        generate_claude_narration(client, "Claude", messages)
        self.assertEqual(client.messages.create.call_args.kwargs["temperature"], 0.7)
        client.messages.create.return_value.stop_reason = "max_tokens"
        with self.assertRaisesRegex(ValueError, "truncated"):
            generate_claude_narration(client, "Claude Sonnet 5.6", messages)
