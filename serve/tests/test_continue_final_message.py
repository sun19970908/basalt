"""continue_final_message: the generation continues the final assistant message instead of starting a new one
(llama.cpp's request field and HF transformers' apply_chat_template keyword)."""
from __future__ import annotations

import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, openai_to_messages, parse_continue_final_message
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096
OPEN = "<|im_start|>assistant\n"
THINK = "<think>\n"


class ContinueFinalMessage(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "ok", max_context=CTX), self.tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))

    def rendered(self, messages, **body):
        msgs, tools, kwargs = openai_to_messages({"messages": messages, **body})
        return self.svc.render_prompt(msgs, tools, kwargs)

    def history(self, messages, **body):
        msgs, tools, kwargs = openai_to_messages({"messages": messages[:-1], **body})
        return self.svc.render_prompt(msgs, tools, kwargs)

    # -- the value ---------------------------------------------------------------------------------------------
    def test_parse(self):
        self.assertIsNone(parse_continue_final_message(None))
        self.assertIsNone(parse_continue_final_message(False))
        self.assertIs(parse_continue_final_message(True), True)
        self.assertEqual(parse_continue_final_message("content"), "content")
        self.assertEqual(parse_continue_final_message("reasoning_content"), "reasoning_content")
        for bad in ("yes", "Content", 1, 0.0, [], {}, "true"):
            with self.assertRaises(ValueError):
                parse_continue_final_message(bad)

    def test_kwarg_spelling_and_the_body_wins(self):
        msgs, _, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"},
                                                           {"role": "assistant", "content": "a"}],
                                              "chat_template_kwargs": {"continue_final_message": "content"}})
        self.assertEqual(kwargs["continue_final_message"], "content")
        msgs, _, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"},
                                                           {"role": "assistant", "content": "a"}],
                                              "continue_final_message": "reasoning_content",
                                              "chat_template_kwargs": {"continue_final_message": "content"}})
        self.assertEqual(kwargs["continue_final_message"], "reasoning_content")
        _, _, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("continue_final_message", kwargs)

    def test_thinking_off_keeps_the_continuation(self):
        # thinking off replaces the kwargs wholesale; the continuation must survive that
        msgs, _, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "hi"},
                                                           {"role": "assistant", "content": "a"}],
                                              "enable_thinking": False,
                                              "continue_final_message": "content"})
        self.assertEqual(kwargs, {"enable_thinking": False, "continue_final_message": "content"})

    # -- the prompt --------------------------------------------------------------------------------------------
    def test_content_continues_the_answer(self):
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "The answer is"}]
        out = self.rendered(messages, continue_final_message="content")
        # the history's own generation prompt, its thinking block closed empty, then the message's content
        self.assertEqual(out, self.history(messages) + "\n</think>\n\nThe answer is")
        self.assertEqual(out.count(OPEN), 1)          # one turn opener, not a fresh assistant turn after the message

    def test_content_with_reasoning_closes_the_block(self):
        messages = [{"role": "user", "content": "hi"},
                    {"role": "assistant", "reasoning_content": "Let me check", "content": "The answer is"}]
        out = self.rendered(messages, continue_final_message="content")
        self.assertEqual(out, self.history(messages) + "Let me check\n</think>\n\nThe answer is")

    def test_reasoning_keeps_the_block_open(self):
        messages = [{"role": "user", "content": "hi"},
                    {"role": "assistant", "reasoning_content": "Let me", "content": ""}]
        out = self.rendered(messages, continue_final_message="reasoning_content")
        self.assertEqual(out, self.history(messages) + "Let me")
        self.assertNotIn("</think>", out)

    def test_auto_picks_the_block_that_is_there(self):
        only_reasoning = [{"role": "user", "content": "hi"},
                          {"role": "assistant", "reasoning_content": "Let me", "content": ""}]
        self.assertEqual(self.rendered(only_reasoning, continue_final_message=True),
                         self.rendered(only_reasoning, continue_final_message="reasoning_content"))
        with_content = [{"role": "user", "content": "hi"},
                        {"role": "assistant", "reasoning_content": "Let me", "content": "the"}]
        self.assertEqual(self.rendered(with_content, continue_final_message=True),
                         self.rendered(with_content, continue_final_message="content"))

    def test_thinking_off_prompt_is_continued_the_same(self):
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]
        out = self.rendered(messages, enable_thinking=False, continue_final_message="content")
        # thinking off renders the empty block itself, so the continuation is that prompt plus the content
        self.assertEqual(out, self.history(messages, enable_thinking=False) + "yes")

    def test_the_history_is_rendered_as_usual(self):
        messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"}]
        out = self.rendered(messages, continue_final_message="content")
        self.assertTrue(out.startswith(self.history(messages)))
        self.assertIn("be brief", out)

    def test_marked_literals_in_the_continued_text_stay_text(self):
        # a literal <think> in the client's final message is escaped, as everywhere else, and comes back as text
        body = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "say <think> out loud"}]
        msgs, tools, kwargs = openai_to_messages({"messages": body, "continue_final_message": "content"})
        prompt, plain, _ = self.svc.render_text(msgs, tools, kwargs)
        self.assertIn("say <think> out loud", prompt)
        self.assertTrue(plain)                        # the span to encode as plain text, not as a control token

    # -- refusals ----------------------------------------------------------------------------------------------
    def test_a_last_user_message_is_refused(self):
        with self.assertRaises(ValueError) as e:
            self.rendered([{"role": "user", "content": "hi"}], continue_final_message="content")
        self.assertIn("last message to be an assistant message", str(e.exception))

    def test_an_assistant_with_calls_is_refused(self):
        messages = [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {
                        "name": "Bash", "arguments": "{}"}}]}]
        with self.assertRaises(ValueError) as e:
            self.rendered(messages, continue_final_message="content")
        self.assertIn("tool_calls", str(e.exception))


if __name__ == "__main__":
    unittest.main()
