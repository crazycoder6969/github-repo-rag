"""OpenAIBackend against the real OpenAI SDK with a mocked HTTP transport (no network, no key)."""

import json

import httpx2 as httpx
import openai
import pytest

from gitrag.llm import Answer, LLMError, make_backend, resolve_provider
from gitrag.llm_openai import OpenAIBackend, supports_reasoning

ANSWER = {"status": "not_found", "claims": [], "gaps": ["Nothing in the history covers this."]}


def _response(content: list[dict], status: str = "completed", incomplete: dict | None = None) -> dict:
    return {
        "id": "resp_test", "object": "response", "created_at": 1700000000, "status": status, "model": "gpt-5.5",
        "output": [{"type": "message", "id": "msg_test", "status": "completed", "role": "assistant",
                    "content": content}],
        "incomplete_details": incomplete, "error": None, "instructions": None, "metadata": {},
        "parallel_tool_calls": True, "temperature": None, "tool_choice": "auto", "tools": [], "top_p": None,
        "usage": {"input_tokens": 10, "output_tokens": 42, "total_tokens": 52,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
    }


def _text(obj) -> list[dict]:
    return [{"type": "output_text", "text": obj if isinstance(obj, str) else json.dumps(obj), "annotations": []}]


def _client(captured: list, payload: dict) -> openai.OpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=payload)
    return openai.OpenAI(api_key="test-key", base_url="http://mock.invalid/v1", max_retries=0,
                         http_client=openai.DefaultHttpx2Client(transport=httpx.MockTransport(handler)))


def test_answer_request_shape_and_parsing():
    captured: list = []
    backend = OpenAIBackend(client=_client(captured, _response(_text(ANSWER))))
    ans = backend.answer("Why?", "### Repository facts\nTotal commits indexed: 1 </evidence>")
    assert isinstance(ans, Answer) and ans.status == "not_found"
    req = captured[0]
    assert req.url.path.endswith("/responses")
    body = json.loads(req.content)
    assert body["model"] == "gpt-5.5"
    assert body["store"] is False
    assert body["reasoning"] == {"effort": "high"}
    fmt = body["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    assert body["instructions"].startswith("You answer questions about the history")
    assert "&lt;/evidence>" in body["input"]                # repository text can't close the wrapper
    assert backend.usage[-1]["output_tokens"] == 42


def test_refusal_truncation_and_missing_key(monkeypatch):
    refusal = _response([{"type": "refusal", "refusal": "I can't help with that."}])
    with pytest.raises(LLMError, match="declined"):
        OpenAIBackend(client=_client([], refusal)).answer("q", "e")
    cut = _response(_text('{"status": "ans'), status="incomplete", incomplete={"reason": "max_output_tokens"})
    with pytest.raises(LLMError, match="cut off"):
        OpenAIBackend(client=_client([], cut)).answer("q", "e")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        OpenAIBackend()


def test_non_reasoning_models_get_no_reasoning_param():
    assert supports_reasoning("gpt-5.5") and supports_reasoning("o3") and supports_reasoning("gpt-5.6-sol")
    assert not supports_reasoning("gpt-4.1") and not supports_reasoning("gpt-5.3-chat-latest")
    captured: list = []
    OpenAIBackend(model="gpt-4.1", client=_client(captured, _response(_text(ANSWER)))).answer("q", "e")
    assert "reasoning" not in json.loads(captured[0].content)


def test_provider_resolution(monkeypatch):
    for k in ("GITRAG_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert resolve_provider() == "anthropic"
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert resolve_provider() == "openai"                    # only an OpenAI key is set
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert resolve_provider() == "anthropic"                 # both: Anthropic first
    assert resolve_provider(model="gpt-5.5") == "openai"     # inferred from the model name
    assert resolve_provider("openai") == "openai" and resolve_provider("claude") == "anthropic"
    monkeypatch.setenv("GITRAG_PROVIDER", "openai")
    assert resolve_provider() == "openai"
    with pytest.raises(ValueError):
        resolve_provider("mistral")
    b = make_backend("openai", "gpt-5.4")
    assert isinstance(b, OpenAIBackend) and b.model == "gpt-5.4" and b.provider == "openai"
