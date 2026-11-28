"""ClaudeBackend against the real Anthropic SDK with a mocked HTTP transport (no network, no key)."""

import json

import anthropic
import httpx2
import pytest

from gitrag.llm import Answer, ClaudeBackend, LLMError


def _sse(payload_text: str, stop_reason: str = "end_turn") -> bytes:
    events = [
        ("message_start", {"type": "message_start", "message": {
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 0}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": payload_text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                           "usage": {"output_tokens": 42}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


def _client(captured: list, body: bytes) -> anthropic.Anthropic:
    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    return anthropic.Anthropic(api_key="test-key", base_url="http://mock.invalid", max_retries=0,
                               http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))


ANSWER_JSON = json.dumps({"status": "not_found", "claims": [], "gaps": ["Nothing in the history covers this."]})


def test_answer_request_shape_and_parsing():
    captured: list = []
    backend = ClaudeBackend(client=_client(captured, _sse(ANSWER_JSON)))
    ans = backend.answer("Why?", "### Repository facts\nTotal commits indexed: 1")
    assert isinstance(ans, Answer) and ans.status == "not_found"

    req = captured[0]
    body = json.loads(req.content)
    assert body["model"] == "claude-opus-5-5"
    assert body["stream"] is True
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "high"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in req.headers.get("anthropic-beta", "")
    assert "temperature" not in body and "budget_tokens" not in json.dumps(body)
    assert body["messages"][0]["content"].startswith("<evidence>")
    assert backend.usage[-1]["output_tokens"] == 42


def test_refusal_and_truncation_raise():
    with pytest.raises(LLMError, match="declined"):
        ClaudeBackend(client=_client([], _sse(ANSWER_JSON, "refusal"))).answer("q", "e")
    with pytest.raises(LLMError, match="cut off"):
        ClaudeBackend(client=_client([], _sse('{"status": "ans', "max_tokens"))).answer("q", "e")
    with pytest.raises(LLMError, match="cut off"):
        ClaudeBackend(client=_client([], _sse(ANSWER_JSON, "max_tokens"))).answer("q", "e")
