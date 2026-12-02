"""Ask the Twin (Phase 7, task C3): grounded answers, template fallback, and the rate limit."""

import asyncio
import json
import warnings
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from causaltwin.api.app import create_app
from causaltwin.api.assistant import (
    CANT_COMPUTE,
    RateLimiter,
    TwinTools,
    ask,
    numbers_in_text,
    ungrounded_numbers,
)
from causaltwin.config import SESSION_HEADER
from causaltwin.intelligence.training import train_models

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """One app for the module; the shared live loop is stepped so risk estimates exist."""
    app = create_app(models=train_models(), autostart=False)
    with TestClient(app) as test_client:
        assert test_client.post("/sim/control", json={"action": "step", "value": 150}).status_code == 200
        yield test_client


def _tools(client: TestClient) -> TwinTools:
    """The tools bound to the shared session."""
    state = client.app.state.causaltwin  # type: ignore[attr-defined]
    return TwinTools(state, state.live)


class ScriptedClient:
    """A fake chat model: first asks for the given tool calls, then answers with the given text."""

    model = "scripted-test-model"

    def __init__(self, tool_calls: list[tuple[str, dict[str, Any]]], answer: str) -> None:
        """Keep the script."""
        self.tool_calls = tool_calls
        self.answer = answer
        self.turns: list[list[dict[str, Any]]] = []

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """Tool calls on the first turn, the answer afterwards (the answer may use the tool results)."""
        self.turns.append(messages)
        if len(self.turns) == 1 and self.tool_calls:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call-{index}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                    for index, (name, arguments) in enumerate(self.tool_calls)
                ],
            }
        results = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
        return {"content": self.answer.format(*results), "tool_calls": []}


def test_numbers_are_read_like_a_reader_would() -> None:
    """Percentages, thousands separators and decimals are numbers; identifiers such as B3 or t-1 are not."""
    assert numbers_in_text("Risk 34.7% then 8%, speed 4,300 rpm") == [(34.7, 1), (8.0, 0), (4300.0, 0)]
    assert numbers_in_text("B3 at t-1 with x2") == []


def test_grounding_accepts_rounded_tool_values_and_rejects_invented_ones() -> None:
    """A probability may be written as a rounded percentage; a number no tool returned is flagged."""
    sources = [{"risk_before": 0.3467, "risk_after": 0.0786, "lever": "load_pct", "change_pct": -10.0}]
    assert ungrounded_numbers("Risk drops from 34.7% to 7.9% if load is cut by 10%.", sources) == []
    assert ungrounded_numbers("Risk drops from 35% to 8%.", sources) == []
    assert ungrounded_numbers("Risk drops by 26.8 points.", sources) == ["26.8"]  # a difference it computed
    assert ungrounded_numbers("Cut load by 15%.", sources, question="What if I cut load by 15%?") == []


def test_template_answers_cover_the_common_questions(client: TestClient) -> None:
    """Without a model, the common questions get template answers built from the tools; others get "can't"."""
    questions = {
        "Why is risk rising?": "root_cause",
        "What if I cut load by 10%?": "what_if",
        "Is vibration a cause?": "edge_evidence",
        "What should I do?": "recommendation",
        "How did the benchmark go?": "benchmark_summary",
    }
    for question, tool in questions.items():
        answer = asyncio.run(ask(question, _tools(client), None))
        assert answer.source == "template" and answer.note and "No language model" in answer.note
        assert [call.name for call in answer.tool_calls] == [tool], question
        assert ungrounded_numbers(answer.answer, [call.output for call in answer.tool_calls], question) == []
    vibration = asyncio.run(ask("Is vibration a cause?", _tools(client), None))
    assert vibration.answer.startswith("No") and "symptom" in vibration.answer
    unknown = asyncio.run(ask("What is the weather tomorrow?", _tools(client), None))
    assert unknown.answer.startswith(CANT_COMPUTE) and not unknown.tool_calls


def test_a_grounded_model_answer_is_kept(client: TestClient) -> None:
    """A model answer whose numbers all come from its tool results is returned with the tool calls."""
    scripted = ScriptedClient(
        [("what_if", {"lever": "load_pct", "change_pct": -10})],
        "Cutting load by 10% moves the risk from {0[risk_without_change][probability]:.4f} to "
        "{0[risk_with_change][probability]:.4f}.",
    )
    answer = asyncio.run(ask("What if I cut load by 10%?", _tools(client), scripted))
    assert answer.source == "model" and answer.model == "scripted-test-model" and answer.note is None
    assert [call.name for call in answer.tool_calls] == ["what_if"] and "risk_with_change" in answer.tool_calls[
        0
    ].output
    assert any(message["role"] == "tool" for message in scripted.turns[-1])


def test_a_model_answer_with_an_invented_number_is_replaced_by_the_template(client: TestClient) -> None:
    """If the model writes a number that no tool returned, the answer is withheld and the template is used."""
    scripted = ScriptedClient([("recommendation", {})], "Do the recommended change; it removes 42.5% of the risk.")
    answer = asyncio.run(ask("What should I do?", _tools(client), scripted))
    assert (
        answer.source == "template" and answer.note is not None and "withheld" in answer.note and "42.5" in answer.note
    )
    assert "42.5" not in answer.answer and [call.name for call in answer.tool_calls] == ["recommendation"]
    unsupported = ScriptedClient([], "The bearing will fail in 37 minutes.")  # a number without any tool call
    assert asyncio.run(ask("When will it fail?", _tools(client), unsupported)).source == "template"


def test_the_endpoint_answers_and_rate_limits(client: TestClient) -> None:
    """POST /assistant/ask answers with its tool calls; the limit answers 429; status never shows a key."""
    status = client.get("/assistant/status").json()
    assert status["model_configured"] is False and "key" not in json.dumps(status).lower().replace("keys", "")
    headers = {SESSION_HEADER: "assistant-test-session-0001"}
    body = client.post("/assistant/ask", json={"question": "Is vibration a cause?"}, headers=headers).json()
    assert body["source"] == "template" and body["tool_calls"][0]["name"] == "edge_evidence"
    codes = [
        client.post("/assistant/ask", json={"question": "Is vibration a cause?"}, headers=headers).status_code
        for _ in range(8)
    ]
    assert 429 in codes
    assert client.post("/assistant/ask", json={"question": ""}).status_code == 422
    limiter = RateLimiter(per_session=2, overall=3)
    assert [limiter.allow("a", now=0.0), limiter.allow("a", now=1.0), limiter.allow("a", now=2.0)] == [
        True,
        True,
        False,
    ]
    assert limiter.allow("b", now=3.0) and not limiter.allow("c", now=4.0)  # the overall limit
    assert limiter.allow("a", now=70.0)  # the window has moved on
