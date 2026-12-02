""" "Ask the Twin": a grounded assistant that answers only through the twin's own functions (task C3).

- **Tools.** The assistant can call: the current state, the causal graph, root cause, a what-if, the
  recommendation, the evidence for one edge (including the natural-experiment evidence), and the
  benchmark summary. Each tool returns plain data computed by the twin for the viewer's session.
- **Language model (optional).** With GROQ_API_KEY and CAUSALTWIN_ASSISTANT_MODEL set, a model on
  Groq's OpenAI-compatible chat API chooses the tools and writes the answer. Only the question and the
  tool results of this turn are sent; nothing else (no uploaded data, no other session).
- **Strict grounding.** Every number in the model's answer must match a number from a tool result of
  the same turn (rounding allowed; a probability such as 0.347 may be written as 34.7%), or a number in
  the question. Otherwise the answer is withheld and the template answer is given instead, with a note
  saying why.
- **Fallback.** Without a key, or when the model cannot be reached, deterministic template answers built
  from the same tools cover the common questions ("Why is risk rising?", "What if I cut load by 10%?",
  "Is vibration a cause?", "What should I do?", "How did the benchmark go?"); anything else gets
  "I can't compute that", with the list of questions it can answer.
- **Rate limit.** Per session and overall, so the feature cannot be used to flood the model provider.
"""

import asyncio
import json
import math
import os
import re
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from causaltwin.config import (
    ASSISTANT_API_KEY_ENV,
    ASSISTANT_API_URL,
    ASSISTANT_GLOBAL_REQUESTS_PER_MINUTE,
    ASSISTANT_MAX_TOOL_ROUNDS,
    ASSISTANT_MODEL_ENV,
    ASSISTANT_SESSION_REQUESTS_PER_MINUTE,
    ASSISTANT_TIMEOUT_SECONDS,
    BENCHMARK_RESULTS_PATH,
    LEVER_NAMES,
    OPTIMIZER_TARGET_RISK,
    SECONDS_PER_STEP,
    WHATIF_HORIZON,
)
from causaltwin.engine.natural_experiments import interventional_evidence
from causaltwin.engine.schemas import Intervention
from causaltwin.intelligence.optimizer import recommend

SYSTEM_PROMPT = (
    "You are the assistant of CausalTwin, a causal digital twin of a simulated CNC milling spindle. "
    "Answer only with facts from the tools you call in this conversation. Every number you write must appear "
    "in a tool result of this conversation; you may round it, and you may write a probability such as 0.347 as "
    "34.7%. Never invent, estimate or compute a new number (no differences, sums or averages of your own). If no "
    "tool can answer the question, reply exactly: I can't compute that. Answer in at most four short sentences, "
    "in plain English. The machine and its data are simulated; say so if the user asks about a real machine."
)
CANT_COMPUTE = "I can't compute that."
CAPABILITIES = (
    "I can answer: why the risk is rising, what happens if you change a lever by a percentage (for example "
    '"What if I cut load by 10%?"), whether a variable is a cause of failure, what to do now, and how the '
    "benchmark went."
)
LEVER_WORDS = {
    "load": "load_pct",
    "spindle": "spindle_speed",
    "speed": "spindle_speed",
    "rpm": "spindle_speed",
    "coolant": "coolant_flow",
    "cooling": "coolant_flow",
    "lube": "lube_rate",
    "lubrication": "lube_rate",
    "lubricant": "lube_rate",
    # The cloud service's levers (Phase 7, task C5); only the session's own levers are matched.
    "cache": "cache_hit_rate",
    "replica": "replica_count",
    "capacity": "replica_count",
}
DOWN_WORDS = ("cut", "reduce", "lower", "decrease", "less", "drop", "slow")


class ToolCallRecord(BaseModel):
    """One tool call made while answering, with its result ("How I got this")."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any]


class AssistantAnswer(BaseModel):
    """The answer to one question."""

    question: str
    answer: str
    source: Literal["model", "template"]
    note: str | None = None  # why a template answer was used, or other caveats
    model: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Grounding: every number in an answer must come from a tool result (or the question)
# ---------------------------------------------------------------------------
# A number not glued to a letter, digit, underscore or point (so "B3", "t-1" and "x2" are not numbers).
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z_\d.\-])(-?\d{1,3}(?:,\d{3})+|-?\d+)(?:\.(\d+))?(?![A-Za-z_\d])")


def numbers_in_text(text: str) -> list[tuple[float, int]]:
    """Every number in a text with its number of decimals: "34.7%" -> (34.7, 1), "4,300" -> (4300.0, 0)."""
    found = []
    for match in NUMBER_PATTERN.finditer(text):
        whole, fraction = match.group(1).replace(",", ""), match.group(2) or ""
        found.append((float(f"{whole}.{fraction}" if fraction else whole), len(fraction)))
    return found


def numbers_in_data(data: Any) -> list[float]:
    """Every number in nested tool output, including numbers written inside its strings."""
    values: list[float] = []
    if isinstance(data, bool) or data is None:
        return values
    if isinstance(data, int | float):
        if math.isfinite(float(data)):
            values.append(float(data))
    elif isinstance(data, str):
        values.extend(value for value, _ in numbers_in_text(data))
    elif isinstance(data, dict):
        for item in data.values():
            values.extend(numbers_in_data(item))
    elif isinstance(data, list | tuple):
        for item in data:
            values.extend(numbers_in_data(item))
    return values


def ungrounded_numbers(answer: str, sources: Iterable[Any], question: str = "") -> list[str]:
    """Numbers in the answer that match no number in the sources or the question.

    A number written with d decimals matches a source value if it equals that value, or that value times
    100 (a probability written as a percentage), after rounding to d decimals; the sign may differ ("cut by
    10%" for a change of -10).
    """
    allowed = numbers_in_data(list(sources)) + [value for value, _ in numbers_in_text(question)]
    missing = []
    for value, decimals in numbers_in_text(answer):
        tolerance = 0.5 * 10.0 ** (-decimals) + 1e-9
        if not any(
            abs(abs(value) - abs(candidate)) <= tolerance or abs(abs(value) - abs(100.0 * candidate)) <= tolerance
            for candidate in allowed
        ):
            missing.append(f"{value:g}")
    return missing


# ---------------------------------------------------------------------------
# Tools: the twin's own functions, on the viewer's session
# ---------------------------------------------------------------------------
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "current_state",
            "description": "Current sensor and lever values, the twin's failure risk within the horizon, "
            "and the target.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "causal_graph",
            "description": "The discovered cause-effect links (cause, effect, lag in steps, confidence), the direct "
            "causes of failure, and the symptoms (correlated with failure but not causing it).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "root_cause",
            "description": "Why the risk is what it is now: ranked causal paths to failure with their share.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "what_if",
            "description": "Predicted failure risk within the horizon if one lever is changed by a percentage now.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lever": {"type": "string", "enum": list(LEVER_NAMES)},
                    "change_pct": {"type": "number", "description": "Percent change, for example -10 for 10% less."},
                },
                "required": ["lever", "change_pct"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommendation",
            "description": "The cheapest change that brings the predicted risk below the target, with its effect "
            "and how long it can wait.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edge_evidence",
            "description": "Whether `cause` directly causes `effect` in the discovered graph, with its statistics, "
            "whether `cause` has any causal path to `effect`, and (for levers) the evidence from logged setpoint "
            "changes. Use effect 'failure' to ask whether something causes failure.",
            "parameters": {
                "type": "object",
                "properties": {"cause": {"type": "string"}, "effect": {"type": "string"}},
                "required": ["cause", "effect"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "benchmark_summary",
            "description": "The simulator benchmark: how often CausalTwin and the predictive baselines brought "
            "high-risk moments below the target, and the mean true risk after their actions.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class TwinTools:
    """The tools, bound to one session's live loop and the shared application state."""

    def __init__(self, state: Any, live: Any) -> None:
        """Keep the application state (trained models, natural experiments) and the session's live loop."""
        self.state = state
        self.live = live

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a tool by name; errors become a result the model can read."""
        functions: dict[str, Callable[..., dict[str, Any]]] = {
            "current_state": self.current_state,
            "causal_graph": self.causal_graph,
            "root_cause": self.root_cause,
            "what_if": self.what_if,
            "recommendation": self.recommendation,
            "edge_evidence": self.edge_evidence,
            "benchmark_summary": self.benchmark_summary,
        }
        function = functions.get(name)
        if function is None:
            return {"error": f"Unknown tool {name!r}."}
        try:
            result: dict[str, Any] = function(**arguments)
        except (TypeError, ValueError, KeyError, RuntimeError) as error:
            return {"error": str(error)}
        return result

    def _risk(self, risk: Any) -> dict[str, float] | None:
        """A risk estimate as plain numbers."""
        if risk is None:
            return None
        return {"probability": risk.probability, "lower_90": risk.lower, "upper_90": risk.upper}

    def current_state(self) -> dict[str, Any]:
        """Latest values and the twin's risk."""
        with self.live.lock:
            latest = dict(self.live.buffer.rows[-1]) if len(self.live.buffer) else {}
            risk = self.live.latest_risk
        variables = self.live.engine._require_fitted().variables
        return {
            "simulated": self.live.simulator is not None,
            "step": latest.get("step"),
            "values": {name: latest[name] for name in variables if isinstance(latest.get(name), int | float)},
            "risk_within_horizon": self._risk(risk),
            "horizon_minutes": WHATIF_HORIZON * SECONDS_PER_STEP / 60.0,
            "target_risk": OPTIMIZER_TARGET_RISK,
        }

    def causal_graph(self) -> dict[str, Any]:
        """Discovered edges, failure causes and symptoms."""
        engine = self.live.engine
        graph = engine.get_graph()
        edges = [
            {"cause": edge.cause, "effect": edge.effect, "lag_steps": edge.lag, "confidence": edge.confidence}
            for edge in graph.edges
            if not edge.is_self_loop
        ]
        return {
            "edges": edges,
            "failure_causes": sorted({edge["cause"] for edge in edges if edge["effect"] == "failure"}),
            "symptoms": [symptom.variable for symptom in engine.get_symptoms()],
        }

    def root_cause(self) -> dict[str, Any]:
        """Ranked causal paths to failure for the current state."""
        engine, history = self.live.snapshot()
        result = engine.root_cause(history)
        return {
            "risk_within_horizon": self._risk(result.risk),
            "target_risk": OPTIMIZER_TARGET_RISK,
            "paths": [{"path": path.description, "share": path.share} for path in result.paths[:3]],
            "symptoms": [
                {"variable": symptom.variable, "correlation_with_failure": symptom.correlation}
                for symptom in result.symptoms
            ],
        }

    def what_if(self, lever: str, change_pct: float) -> dict[str, Any]:
        """One lever changed by a percentage now."""
        levers = list(self.live.domain.lever_names)
        if lever not in levers:
            raise ValueError(f"lever must be one of {levers}")
        change = float(change_pct)
        if not -50.0 <= change <= 50.0:
            raise ValueError("change_pct must be between -50 and 50")
        engine, history = self.live.snapshot()
        result = engine.what_if([Intervention(variable=lever, change_type="percent", value=change)], history=history)
        before, after = result.baseline_risk, result.risk
        return {
            "lever": lever,
            "change_pct": change,
            "risk_without_change": self._risk(before),
            "risk_with_change": self._risk(after),
            "risk_change_percentage_points": None if result.risk_change is None else 100.0 * result.risk_change,
            "horizon_minutes": WHATIF_HORIZON * SECONDS_PER_STEP / 60.0,
        }

    def recommendation(self) -> dict[str, Any]:
        """The optimizer's recommendation for the current state (not stored, not applied)."""
        engine, history = self.live.snapshot()
        result = recommend(engine, history.to_numpy(dtype=float), domain=self.live.domain)
        return {
            "headline": result.headline,
            "action_type": result.action_type,
            "changes": [{"lever": c.lever, "change_pct": c.change_pct} for c in result.changes],
            "tool_change": result.tool_change,
            "risk_before": result.risk_before.probability,
            "risk_after": result.risk_after.probability,
            "risk_reduction_percentage_points": 100.0
            * (result.risk_before.probability - result.risk_after.probability),
            "target_risk": result.target_risk,
            "meets_target": result.meets_target,
            "cost": result.cost,
            "act_by": None if result.act_by is None else result.act_by.sentence,
            "causal_paths": result.causal_paths,
        }

    def edge_evidence(self, cause: str, effect: str) -> dict[str, Any]:
        """One cause-effect pair: direct edge, any causal path, symptom status, natural-experiment evidence."""
        from causaltwin.engine.root_cause import ancestors_of

        engine = self.live.engine
        graph = engine.get_graph()
        names = {node.name for node in graph.nodes}
        if cause not in names or effect not in names:
            raise ValueError(f"Unknown variable; known: {sorted(names)}")
        edge = next((e for e in graph.edges if e.cause == cause and e.effect == effect and not e.is_self_loop), None)
        result: dict[str, Any] = {
            "cause": cause,
            "effect": effect,
            "direct_edge": edge is not None,
            "causal_path_exists": cause in ancestors_of(graph, effect),
            "cause_is_symptom_of_failure": cause in {symptom.variable for symptom in engine.get_symptoms()},
        }
        if edge is not None:
            result.update({"lag_steps": edge.lag, "p_value": edge.p_value, "confidence": edge.confidence})
        if cause in self.live.domain.lever_names:
            measurements, changes = self.state.lever_effects(self.live.domain.name)
            evidence = interventional_evidence(measurements, changes, graph, engine.model)
            pair = next((p for p in evidence.pairs if p.lever == cause and p.variable == effect), None)
            if pair is not None:
                result["intervention_evidence"] = {
                    "status": pair.status,
                    "setpoint_changes": pair.n_events,
                    "effect_per_unit": pair.effect,
                    "interval": [pair.lower, pair.upper],
                }
        return result

    def benchmark_summary(self) -> dict[str, Any]:
        """The cached benchmark summary."""
        if not BENCHMARK_RESULTS_PATH.exists():
            raise RuntimeError("No benchmark results are cached.")
        results = json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
        summary = results["summary"]
        labels = summary.get("baseline_labels", {})
        main = summary.get("main_baseline")
        return {
            "cases": results["n_cases"],
            "strongest_baseline": labels.get(main, main),
            "target_risk": results["settings"]["target_risk"],
            "causaltwin": {
                "reached_target": summary["causaltwin"]["n_success"],
                "mean_true_risk_after": summary["causaltwin"]["mean_true_risk_after"],
            },
            "baselines": {
                labels.get(method, method): {
                    "reached_target": row["n_success"],
                    "mean_true_risk_after": row["mean_true_risk_after"],
                    "made_things_worse": row["n_worse_than_no_action"],
                    "no_action_at_high_risk": row["n_false_reassurance"],
                }
                for method, row in summary["baselines"].items()
            },
            "mean_true_risk_with_no_action": summary["mean_true_risk_no_action"],
        }


# ---------------------------------------------------------------------------
# Template answers (no model, or the model's answer was not grounded)
# ---------------------------------------------------------------------------
def _percent(value: float | None) -> str:
    """0.347 -> "34.7%", 0.1 -> "10%", 0.0003 -> "0.03%" (two decimals below 1%)."""
    if value is None:
        return "unknown"
    text = f"{100.0 * value:.2f}" if abs(value) < 0.01 else f"{100.0 * value:.1f}"
    trimmed = text[:-2] if text.endswith(".0") else text
    return f"{trimmed}%"


def tool_specs(levers: Iterable[str]) -> list[dict[str, Any]]:
    """TOOL_SPECS with the what_if tool's lever list set to the session's levers."""
    specs = json.loads(json.dumps(TOOL_SPECS))
    for spec in specs:
        if spec["function"]["name"] == "what_if":
            spec["function"]["parameters"]["properties"]["lever"]["enum"] = list(levers)
    return specs


def _lever_and_change(question: str, levers: Iterable[str] = LEVER_NAMES) -> tuple[str, float] | None:
    """ "What if I cut load by 10%?" -> ("load_pct", -10.0), among the session's `levers`."""
    text = question.lower()
    allowed = set(levers)
    lever = next(
        (name for word, name in LEVER_WORDS.items() if name in allowed and re.search(rf"\b{word}", text)), None
    )
    amount = re.search(r"(\d+(?:\.\d+)?)\s*(%|percent)", text)
    if lever is None or amount is None:
        return None
    value = float(amount.group(1))
    return lever, -value if any(re.search(rf"\b{word}", text) for word in DOWN_WORDS) else value


def _variable(question: str, names: Iterable[str]) -> str | None:
    """A model variable named in the question (with or without underscores)."""
    text = question.lower()
    for name in sorted(names, key=len, reverse=True):
        if name.lower() in text or name.replace("_", " ").lower() in text:
            return name
    first_word = {name.split("_")[0]: name for name in names}
    return next((name for word, name in first_word.items() if re.search(rf"\b{word}\b", text)), None)


def template_answer(question: str, tools: TwinTools) -> tuple[str, list[ToolCallRecord]]:
    """A deterministic answer from the tools for the common questions (every number comes from a tool)."""
    calls: list[ToolCallRecord] = []

    def use(name: str, **arguments: Any) -> dict[str, Any]:
        output = tools.call(name, arguments)
        calls.append(ToolCallRecord(name=name, arguments=arguments, output=output))
        return output

    text = question.lower()
    change = _lever_and_change(question, tools.live.domain.lever_names)
    if change is not None:
        lever, pct = change
        result = use("what_if", lever=lever, change_pct=pct)
        if "error" in result:
            return f"{CANT_COMPUTE} {result['error']}", calls
        before = (result["risk_without_change"] or {}).get("probability")
        after = (result["risk_with_change"] or {}).get("probability")
        return (
            f"Changing {lever} by {pct:+g}% now is predicted to move the failure risk within "
            f"{result['horizon_minutes']:g} minutes from {_percent(before)} to {_percent(after)}.",
            calls,
        )
    if "cause" in text or "symptom" in text:
        names = [node.name for node in tools.live.engine.get_graph().nodes]
        variable = _variable(question, [name for name in names if name != "failure"])
        if variable is None:
            return f"{CANT_COMPUTE} Name a variable, for example: Is vibration a cause of failure?", calls
        result = use("edge_evidence", cause=variable, effect="failure")
        if "error" in result:
            return f"{CANT_COMPUTE} {result['error']}", calls
        if result["direct_edge"]:
            return f"Yes: {variable} is a direct cause of failure in the discovered graph.", calls
        if result["causal_path_exists"]:
            return (
                f"Yes, indirectly: {variable} affects failure through other variables in the discovered graph.",
                calls,
            )
        symptom = (
            " It is a symptom: it moves with failure but does not cause it."
            if result["cause_is_symptom_of_failure"]
            else ""
        )
        return f"No: {variable} has no causal path to failure in the discovered graph.{symptom}", calls
    if any(word in text for word in ("recommend", "what should", "what to do", "fix", "prevent", "how do i")):
        result = use("recommendation")
        if "error" in result:
            return f"{CANT_COMPUTE} {result['error']}", calls
        extra = f" {result['act_by']}" if result.get("act_by") else ""
        return f"{result['headline']}{extra}", calls
    if any(word in text for word in ("benchmark", "baseline", "xgboost", "compare")):
        result = use("benchmark_summary")
        if "error" in result:
            return f"{CANT_COMPUTE} {result['error']}", calls
        strongest = result.get("strongest_baseline")
        main = result["baselines"].get(strongest) if strongest else None
        baseline_text = f"; the strongest predictive baseline ({strongest}) in {main['reached_target']}" if main else ""
        return (
            f"On {result['cases']} simulated high-risk moments, CausalTwin brought the true risk below the "
            f"{_percent(result['target_risk'])} target in {result['causaltwin']['reached_target']}{baseline_text}.",
            calls,
        )
    if "why" in text or "risk" in text:
        result = use("root_cause")
        if "error" in result:
            return f"{CANT_COMPUTE} {result['error']}", calls
        risk = (result["risk_within_horizon"] or {}).get("probability")
        if risk is not None and risk < result["target_risk"]:
            return (
                f"The predicted failure risk is {_percent(risk)}, below the {_percent(result['target_risk'])} "
                "target, so nothing needs explaining right now.",
                calls,
            )
        if not result["paths"]:
            return f"The predicted failure risk is {_percent(risk)}; no causal path stands out.", calls
        top = result["paths"][0]
        symptoms = [item["variable"] for item in result["symptoms"]]
        symptom_text = f" {', '.join(symptoms)} rises too, but only as a symptom." if symptoms else ""
        return (
            f"The predicted failure risk is {_percent(risk)}. The main cause is {top['path']} "
            f"({_percent(top['share'])} of the explained risk).{symptom_text}",
            calls,
        )
    return f"{CANT_COMPUTE} {CAPABILITIES}", calls


# ---------------------------------------------------------------------------
# The language model
# ---------------------------------------------------------------------------
class ChatClient(Protocol):
    """A chat model that can call tools (one completion per call)."""

    model: str

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """The assistant message of one completion (content and/or tool_calls)."""
        ...


class GroqChatClient:
    """Groq's OpenAI-compatible chat completions endpoint."""

    def __init__(self, api_key: str, model: str, url: str = ASSISTANT_API_URL) -> None:
        """Keep the key, model and endpoint (the key is sent only to that endpoint)."""
        self.api_key = api_key
        self.model = model
        self.url = url

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        """One completion, temperature 0, tools offered."""
        async with httpx.AsyncClient(timeout=ASSISTANT_TIMEOUT_SECONDS) as client:
            response = await client.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0,
                },
            )
            response.raise_for_status()
            message: dict[str, Any] = response.json()["choices"][0]["message"]
            return message


def client_from_environment() -> ChatClient | None:
    """A Groq client if both the key and the model are set, otherwise None (template answers only)."""
    api_key, model = os.environ.get(ASSISTANT_API_KEY_ENV, "").strip(), os.environ.get(ASSISTANT_MODEL_ENV, "").strip()
    return GroqChatClient(api_key, model) if api_key and model else None


async def ask(question: str, tools: TwinTools, client: ChatClient | None) -> AssistantAnswer:
    """Answer one question: the model with tools if configured and grounded, else the template answer."""

    async def fallback(reason: str | None, model: str | None = None) -> AssistantAnswer:
        answer, calls = await asyncio.to_thread(template_answer, question, tools)
        return AssistantAnswer(
            question=question, answer=answer, source="template", note=reason, model=model, tool_calls=calls
        )

    if client is None:
        return await fallback("No language model is configured; this answer comes from a fixed template.")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    calls: list[ToolCallRecord] = []
    answer = ""
    try:
        for _ in range(ASSISTANT_MAX_TOOL_ROUNDS + 1):
            message = await client.complete(messages, tool_specs(tools.live.domain.lever_names))
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                answer = str(message.get("content") or "").strip()
                break
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": tool_calls})
            for tool_call in tool_calls:
                name = tool_call["function"]["name"]
                arguments = json.loads(tool_call["function"].get("arguments") or "{}")
                output = await asyncio.to_thread(tools.call, name, arguments if isinstance(arguments, dict) else {})
                calls.append(ToolCallRecord(name=name, arguments=arguments, output=output))
                messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": json.dumps(output)})
    except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as error:
        return await fallback(f"The language model could not be used ({type(error).__name__}).", client.model)
    if not answer:
        return await fallback("The language model gave no answer.", client.model)
    missing = ungrounded_numbers(answer, [call.output for call in calls], question)
    if missing:
        return await fallback(
            f"The language model's answer was withheld: it contained numbers that no tool returned "
            f"({', '.join(missing[:5])}).",
            client.model,
        )
    return AssistantAnswer(question=question, answer=answer, source="model", model=client.model, tool_calls=calls)


# ---------------------------------------------------------------------------
# Rate limit
# ---------------------------------------------------------------------------
class RateLimiter:
    """At most N questions per minute per session, and M overall (sliding one-minute window)."""

    def __init__(
        self,
        per_session: int = ASSISTANT_SESSION_REQUESTS_PER_MINUTE,
        overall: int = ASSISTANT_GLOBAL_REQUESTS_PER_MINUTE,
    ) -> None:
        """Empty windows."""
        self.per_session = per_session
        self.overall = overall
        self.sessions: dict[str, deque[float]] = {}
        self.everyone: deque[float] = deque()

    def allow(self, session_id: str, now: float | None = None) -> bool:
        """Record a question if both limits allow it; False if either is reached."""
        now = time.monotonic() if now is None else now
        window = self.sessions.setdefault(session_id, deque())
        for times in (window, self.everyone):
            while times and now - times[0] > 60.0:
                times.popleft()
        if len(window) >= self.per_session or len(self.everyone) >= self.overall:
            return False
        window.append(now)
        self.everyone.append(now)
        return True
