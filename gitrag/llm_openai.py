"""OpenAI backend: the same prompts and output schemas as the Claude backend, via the Responses API.

Answers produced here go through exactly the same mechanical verification and fact-check pass.
"""

from __future__ import annotations

import os
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .llm import (ANSWER_SYSTEM, JUDGE_SYSTEM, PLAN_SYSTEM, REWRITE_SYSTEM, Answer, LLMError, StandaloneQuestion,
                  Verdicts, _TAG_RE)
from .planner import RetrievalPlan

DEFAULT_OPENAI_MODEL = os.environ.get("GITRAG_OPENAI_MODEL", "gpt-5.5")

T = TypeVar("T", bound=BaseModel)


def supports_reasoning(model: str) -> bool:
    """GPT-5-family and o-series models take a reasoning effort; GPT-4.x and *-chat-latest do not."""
    m = model.lower()
    if "chat" in m or m.startswith(("gpt-4", "gpt-3")):
        return False
    return m.startswith("gpt-5") or bool(re.match(r"o\d", m))


class OpenAIBackend:
    provider = "openai"

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL, client=None, *, plan_effort: str = "low",
                 answer_effort: str = "high", judge_effort: str = "medium", max_output_tokens: int = 64_000,
                 reasoning: bool | None = None):
        if client is None:
            try:
                import openai
            except ImportError as e:
                raise LLMError("The OpenAI provider needs the `openai` package: pip install openai") from e
            try:
                client = openai.OpenAI()
            except openai.OpenAIError as e:
                raise LLMError("No OpenAI API key found. Set OPENAI_API_KEY, or use retrieval-only mode "
                               "(--no-llm) instead.") from e
        self.client = client
        self.model = model
        self.plan_effort = plan_effort
        self.answer_effort = answer_effort
        self.judge_effort = judge_effort
        self.max_output_tokens = max_output_tokens
        self.reasoning = supports_reasoning(model) if reasoning is None else reasoning
        self.usage: list[dict] = []

    def _call(self, system: str, user: str, schema: type[T], effort: str) -> T:
        kwargs = dict(
            model=self.model,
            instructions=system,
            input=user,
            text_format=schema,
            max_output_tokens=self.max_output_tokens,
            store=False,                      # do not keep repository content on OpenAI's side
        )
        if self.reasoning:
            kwargs["reasoning"] = {"effort": effort}
        try:
            resp = self.client.responses.parse(**kwargs)
        except ValidationError as e:
            raise LLMError("The model's output was cut off or did not match the expected schema "
                           f"({e.error_count()} validation error(s)); try a narrower question.") from e
        u = getattr(resp, "usage", None)
        if u is not None:
            self.usage.append({"input_tokens": getattr(u, "input_tokens", None),
                               "output_tokens": getattr(u, "output_tokens", None)})
        for item in resp.output or []:
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    raise LLMError(f"The model declined the request: {getattr(part, 'refusal', '')}".strip())
        if resp.status == "incomplete":
            reason = getattr(resp.incomplete_details, "reason", None) or "incomplete"
            raise LLMError(f"The model's output was cut off ({reason}); try a narrower question.")
        parsed = resp.output_parsed
        if parsed is None:
            raise LLMError("The model did not return output matching the expected schema.")
        return parsed

    def plan(self, question: str, overview: str) -> RetrievalPlan:
        user = f"<repository_overview>\n{overview}\n</repository_overview>\n\n<question>\n{question}\n</question>"
        return self._call(PLAN_SYSTEM, user, RetrievalPlan, self.plan_effort)

    def answer(self, question: str, evidence: str) -> Answer:
        evidence = _TAG_RE.sub(lambda m: m.group(0).replace("<", "&lt;"), evidence)
        user = (f"<evidence>\n{evidence}\n</evidence>\n\n<question>\n{question}\n</question>\n\n"
                "Answer using only the evidence above, following the rules.")
        return self._call(ANSWER_SYSTEM, user, Answer, self.answer_effort)

    def judge(self, claims: str) -> Verdicts:
        return self._call(JUDGE_SYSTEM, claims, Verdicts, self.judge_effort)

    def rewrite(self, history: str, question: str) -> str:
        user = f"<conversation>\n{history}\n</conversation>\n\n<latest_message>\n{question}\n</latest_message>"
        return self._call(REWRITE_SYSTEM, user, StandaloneQuestion, self.plan_effort).question
