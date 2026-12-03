"""Text-only Ollama adapter for the project's pinned local model.

No proxies, redirects, cloud fallback, downloads, or automatic retries are used.
The local server should additionally be started with OLLAMA_NO_CLOUD=1.
Schema syntax is requested from Ollama; callers must still validate fields,
source IDs, and factual support before accepting model-generated memories.
"""

from __future__ import annotations

import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


LOCAL_MODEL = "qwen3.5:4b"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class LocalModelError(RuntimeError):
    """A local request failed or did not produce a complete usable response."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _loads(text):
    return json.loads(text, parse_constant=_reject_constant)


def _local_url(value):
    if not isinstance(value, str) or any(c.isspace() for c in value) or "\\" in value:
        raise ValueError("base_url must be a loopback HTTP URL without whitespace")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid local Ollama URL") from exc
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("Only loopback HTTP URLs without credentials, path, query, or fragment are allowed")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Invalid local Ollama port")
    # Resolve the special name deterministically without DNS or hosts-file lookup.
    host = "[::1]" if parsed.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{port if port is not None else 80}"


class LocalModel:
    def __init__(self, base_url="http://127.0.0.1:11434", model=LOCAL_MODEL, timeout=180, context_length=4096):
        self.base_url = _local_url(base_url)
        if model != LOCAL_MODEL:
            raise ValueError(f"Only the pinned local model {LOCAL_MODEL!r} is allowed")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        self.model = model
        self.timeout = timeout
        if context_length not in (4096,8192,16384):
            raise ValueError('context_length must be 4096, 8192 or 16384 for this local deployment')
        self.context_length=context_length
        # Explicit empty ProxyHandler prevents environment and Windows system
        # proxies from receiving local conversation contents.
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())

    def _request(self, path, payload=None):
        # Revalidate mutable configuration too: changing a client attribute
        # must not silently turn a local-only adapter into a remote client.
        url = _local_url(self.base_url) + path
        data = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        request = Request(url, data=data, headers=headers, method="GET" if payload is None else "POST")
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                if response.geturl() != url:
                    raise LocalModelError("Unexpected redirect from local Ollama")
                body = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            if 300 <= exc.code < 400:
                raise LocalModelError("Redirect from local Ollama was blocked") from exc
            detail = exc.read(1500).decode("utf-8", errors="replace")
            raise LocalModelError(f"Local Ollama HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LocalModelError(f"Could not reach local Ollama at {self.base_url}: {exc}") from exc
        if len(body) > MAX_RESPONSE_BYTES:
            raise LocalModelError("Local Ollama response exceeded the response size limit")
        try:
            result = _loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise LocalModelError("Local Ollama returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise LocalModelError("Local Ollama response must be a JSON object")
        if result.get("error"):
            raise LocalModelError(f"Local Ollama error: {result['error']}")
        return result

    def chat(self, messages: list[dict], schema: dict | None = None, max_output=768, *, temperature=0) -> dict:
        if self.model != LOCAL_MODEL:
            raise ValueError(f"Only the pinned local model {LOCAL_MODEL!r} is allowed")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        clean_messages = []
        for message in messages:
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] not in {"system", "user", "assistant"}
                    or not isinstance(message["content"], str)):
                raise ValueError("Each text-only message must contain a supported role and string content")
            clean_messages.append(dict(message))
        if schema is not None and not isinstance(schema, dict):
            raise ValueError("schema must be a JSON Schema object or None")
        if type(max_output) is not int or not 1 <= max_output <= 4096:
            raise ValueError("max_output must be an integer between 1 and 4096")
        if isinstance(temperature,bool) or not isinstance(temperature,(int,float)) or not math.isfinite(temperature) or not 0<=temperature<=2:
            raise ValueError('temperature must be a finite number in [0,2]')
        payload = {
            "model": self.model,
            "messages": clean_messages,
            "think": False,
            "stream": False,
            "keep_alive": "5m",
            "options": {"num_ctx": self.context_length, "num_predict": max_output, "temperature": temperature},
        }
        if schema is not None:
            payload["format"] = schema
        result = self._request("/api/chat", payload)
        if result.get("done") is not True:
            raise LocalModelError("Local model response is incomplete")
        reason = result.get("done_reason")
        if reason == "length":
            raise LocalModelError("Local model response was truncated at the output token limit")
        if reason != "stop":
            raise LocalModelError(f"Local model did not finish normally: done_reason={reason!r}")
        if result.get("model") != self.model:
            raise LocalModelError("Response model differs from the pinned local model")
        message = result.get("message")
        if (not isinstance(message, dict) or message.get("role") != "assistant"
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise LocalModelError("Local model response is missing assistant message content")
        if schema is not None:
            try:
                _loads(message["content"])
            except ValueError as exc:
                raise LocalModelError("Local model returned invalid structured JSON content") from exc
        return result

    def status(self) -> dict:
        return self._request("/api/ps")

    def models(self) -> dict:
        return self._request("/api/tags")
