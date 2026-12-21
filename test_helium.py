import unittest
from unittest.mock import patch

from utils.helium import generate_narration


class HeliumNarrationTests(unittest.TestCase):
    @patch("utils.helium.requests.post")
    def test_segments_and_thinking(self, post):
        parts = [{"thought": True, "text": "hidden"}, {"text": "one"}, {"text": " two"}]
        post.return_value.json.return_value = {"candidates": [{"content": {"parts": parts}}]}
        content = [{"type": "text", "text": "write"},
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YWJj"}},
                   {"type": "text", "text": "segment 1"}]
        for level in ("minimal", "low", "medium", "high", "xhigh"):
            self.assertEqual(generate_narration("fake", content, level, 99999), "one two")
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["generationConfig"], {
                "thinkingConfig": {"thinkingLevel": level.upper()}, "maxOutputTokens": 65536
            })
            self.assertEqual(payload["contents"][0]["parts"], [
                {"text": "write"}, {"inlineData": {"mimeType": "image/jpeg", "data": "YWJj"}}, {"text": "segment 1"}
            ])

    @patch("utils.helium.requests.post")
    def test_partial_script_is_rejected(self, post):
        post.return_value.json.return_value = {"candidates": [{"finishReason": "MAX_TOKENS"}]}
        with self.assertRaisesRegex(ValueError, "truncated"):
            generate_narration("fake", [], "high", 500)
