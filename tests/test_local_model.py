import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest
from unittest.mock import patch
from urllib.error import URLError

from associative_memory.local_model import LOCAL_MODEL, LocalModel, LocalModelError


class LocalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _handle(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.server.calls.append((self.command, self.path, json.loads(body) if body else None))
                status, headers, response = self.server.responses.pop(0)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(response)

            do_POST = _handle
            do_GET = _handle

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        self.server.calls = []
        self.server.responses = []
        self.client = LocalModel(self.url)
        self.messages = [{"role": "user", "content": "提取记忆"}]

    def reply(self, result, status=200):
        self.server.responses.append((status, {"Content-Type": "application/json"}, json.dumps(result, ensure_ascii=False).encode("utf-8")))

    def complete(self, content='{"memories": []}', **kwargs):
        return {"model": LOCAL_MODEL, "message": {"role": "assistant", "content": content},
                "done": True, "done_reason": "stop", "eval_count": 5,
                "eval_duration": 1000, **kwargs}

    def test_complete_structured_response_and_exact_local_options(self):
        response = self.complete()
        self.reply(response)
        schema = {"type": "object", "properties": {"memories": {"type": "array"}}, "required": ["memories"]}
        self.assertEqual(self.client.chat(self.messages, schema=schema), response)
        method, path, body = self.server.calls[0]
        self.assertEqual((method, path), ("POST", "/api/chat"))
        self.assertEqual(body["model"], LOCAL_MODEL)
        self.assertIs(body["think"], False)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["options"], {"num_ctx": 4096, "num_predict": 768, "temperature": 0})
        self.assertEqual(body["format"], schema)
        self.assertEqual(body["messages"], self.messages)

    def test_native_reader_sampling_and_context_are_explicit(self):
        client=LocalModel(self.url,context_length=16384)
        self.reply(self.complete())
        client.chat(self.messages,max_output=1024,temperature=0.7)
        self.assertEqual(self.server.calls[-1][2]['options']['num_ctx'],16384)
        self.assertEqual(self.server.calls[-1][2]['options']['temperature'],0.7)
        for invalid in [True,-1,float('nan'),3]:
            with self.assertRaises(ValueError):client.chat(self.messages,temperature=invalid)

    def test_remote_credentials_and_ambiguous_urls_are_rejected_before_request(self):
        invalid = ["https://example.com", "http://192.168.1.1:11434", "http://127.0.0.1.evil.test",
                   "http://127.1:11434", "http://2130706433:11434", "http://user:secret@127.0.0.1:11434",
                   "http://127.0.0.1:11434/path", "http://127.0.0.1:11434?key=x", "http://127.0.0.1:11434#frag",
                   "http://localhost:0", "http://localhost:99999", "http://localhost:11434\\@example.com",
                   " http://127.0.0.1:11434"]
        for url in invalid:
            with self.subTest(url=url), self.assertRaises(ValueError):
                LocalModel(url)
        self.assertEqual(self.server.calls, [])
        self.assertEqual(LocalModel("http://localhost:11434/").base_url, "http://127.0.0.1:11434")
        self.assertEqual(LocalModel("http://[::1]:11434").base_url, "http://[::1]:11434")

    def test_unapproved_models_are_rejected(self):
        for name in ["qwen3.5:4b-cloud", "qwen3.5:cloud", "https://example.com/model", "community/qwen3.5:4b", "qwen3:4b"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                LocalModel(self.url, model=name)

    def test_environment_proxy_is_not_used(self):
        self.reply({"models": []})
        with patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1", "NO_PROXY": ""}):
            self.assertEqual(LocalModel(self.url).models(), {"models": []})
        self.assertEqual(self.server.calls[0][:2], ("GET", "/api/tags"))

    def test_redirect_is_blocked_without_followup_or_retry(self):
        self.server.responses.append((302, {"Location": "http://example.com/private"}, b""))
        with self.assertRaisesRegex(LocalModelError, "Redirect"):
            self.client.chat(self.messages)
        self.assertEqual(len(self.server.calls), 1)

    def test_http_failure_has_no_retry(self):
        self.reply({"error": "model not found"}, 404)
        with self.assertRaisesRegex(LocalModelError, "HTTP 404"):
            self.client.chat(self.messages)
        self.assertEqual(len(self.server.calls), 1)

    def test_incomplete_truncated_and_missing_content_are_rejected(self):
        cases = [(self.complete(done=False), "incomplete"),
                 (self.complete(done_reason="length"), "truncated"),
                 (self.complete(done_reason=None), "normally"),
                 (self.complete(content=""), "missing"),
                 (self.complete(message={}), "missing"),
                 (self.complete(model="cloud:other"), "differs")]
        for response, message in cases:
            with self.subTest(message=message):
                self.reply(response)
                with self.assertRaisesRegex(LocalModelError, message):
                    self.client.chat(self.messages)

    def test_invalid_json_and_structured_content_are_rejected(self):
        self.server.responses.append((200, {}, b"not json"))
        with self.assertRaisesRegex(LocalModelError, "invalid JSON"):
            self.client.chat(self.messages)
        self.reply(self.complete(content="{broken"))
        with self.assertRaisesRegex(LocalModelError, "structured JSON"):
            self.client.chat(self.messages, schema={"type": "object"})
        self.reply({"models": [], "value": float("nan")})
        with self.assertRaisesRegex(LocalModelError, "invalid JSON"):
            self.client.models()

    def test_status_and_plain_chat(self):
        self.reply({"models": [{"name": LOCAL_MODEL, "size_vram": 3000000000}]})
        self.assertEqual(self.client.status()["models"][0]["name"], LOCAL_MODEL)
        self.assertEqual(self.server.calls[-1][:2], ("GET", "/api/ps"))
        self.reply(self.complete(content="这是一条本地回答。"))
        self.assertEqual(self.client.chat(self.messages, max_output=128)["message"]["content"], "这是一条本地回答。")
        self.assertNotIn("format", self.server.calls[-1][2])
        self.assertEqual(self.server.calls[-1][2]["options"]["num_predict"], 128)

    def test_input_errors_do_not_make_requests(self):
        for messages in [[], {}, [{"role": "user", "content": 1}], [{"role": "tool", "content": "x"}],
                         [{"role": "user", "content": "x", "images": ["large"]}]]:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                self.client.chat(messages)
        for value in [0, -1, 4097, True, 1.5]:
            with self.subTest(max_output=value), self.assertRaises(ValueError):
                self.client.chat(self.messages, max_output=value)
        self.assertEqual(self.server.calls, [])

    def test_connection_failure_is_clear_and_configuration_stays_local(self):
        with patch.object(self.client._opener, "open", side_effect=URLError("connection refused")) as opening:
            with self.assertRaisesRegex(LocalModelError, "Could not reach local Ollama"):
                self.client.chat(self.messages)
            self.assertEqual(opening.call_count, 1)
        self.client.base_url = "https://example.com"
        with self.assertRaises(ValueError):
            self.client.models()
        self.client.model = "some-model:cloud"
        with self.assertRaises(ValueError):
            self.client.chat(self.messages)
        self.assertEqual(self.server.calls, [])


if __name__ == "__main__":
    unittest.main()
