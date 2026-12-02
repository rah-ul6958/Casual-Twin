"""REST and WebSocket routes.

Live routes work on the viewer's own simulation (its session, attached to the request by the
session middleware in app.py); see causaltwin/api/sessions.py. Each session simulates one domain
(the CNC spindle or the cloud service, Phase 7 task C5); levers, faults, scenarios and the true graph
follow that domain.
"""

import asyncio
import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from causaltwin.api.assistant import AssistantAnswer, TwinTools, ask
from causaltwin.api.incident_report import IncidentReportError, build_incident_report, markdown_to_pdf
from causaltwin.api.live import GROUND_TRUTH_LABEL, DemoUnavailableError, LiveLoop, SimulatorRequiredError
from causaltwin.api.schemas import (
    ActionResponse,
    AssistantRequest,
    ByodResponse,
    DomainRequest,
    DoseResponseResponse,
    EdgeEvidenceResponse,
    FaultRequest,
    GraphResponse,
    HealthResponse,
    InterventionalEvidenceResponse,
    ModelCardsResponse,
    Provenance,
    RecommendResponse,
    RootCauseResponse,
    ScenarioRequest,
    SimControlRequest,
    SimStatus,
    WhatIfRequest,
    WhatIfResponse,
)
from causaltwin.api.sessions import Session, requested_session_id, session_of
from causaltwin.api.state import AppState
from causaltwin.config import (
    ALLOW_BENCHMARK_RUN_ENV,
    BASELINE_METHOD_LABELS,
    BENCHMARK_RESULTS_PATH,
    BOOTSTRAP_RESAMPLES,
    BYOD_MAX_COLUMNS,
    BYOD_MAX_ROWS,
    BYOD_MAX_UPLOAD_BYTES,
    BYOD_REQUEST_TIMEOUT_SECONDS,
    CLOUD_RESULTS_PATH,
    FAILURE_MODEL_KIND,
    FAILURE_MODEL_KINDS,
    HEAVY_REQUEST_TIMEOUT_SECONDS,
    LIVE_SEED,
    MAIN_BASELINE,
    MEASURED_VARIABLES,
    OPTIMIZER_TARGET_RISK,
    SIM_STEP_MAX,
    VALIDATION_RESULTS_PATH,
    WHATIF_PERCENT_LIMITS,
)
from causaltwin.domains import DOMAINS, DomainSpec, get_domain
from causaltwin.engine.natural_experiments import evidence_for_engine_data, interventional_evidence
from causaltwin.engine.schemas import Intervention
from causaltwin.engine.twin import CausalTwinEngine, EngineSettings
from causaltwin.ingestion import data_quality_report, load_csv
from causaltwin.intelligence.benchmark import run_benchmark
from causaltwin.intelligence.optimizer import dose_response
from causaltwin.intelligence.schemas import DoseResponse
from causaltwin.utils.activity_log import get_activity_logger, set_log_session

router = APIRouter()
ResultType = TypeVar("ResultType")
SCATTER_POINTS = 400
UPLOADED_NOTE = (
    "Uploaded data: no simulator ground truth is available, so these results cannot be validated "
    "against a known true graph."
)
DISCOVERY_METHOD = (
    "PCMCI MCI test (tigramite ParCorr) with the full candidate set as conditions and a joint test "
    "over each cause's lags; failure causes by multivariate logistic regression; edge confidence by "
    "moving-block bootstrap"
)


def _state(request: Request) -> AppState:
    """The application state."""
    state: AppState = request.app.state.causaltwin
    return state


def _session(request: Request) -> Session:
    """The viewer's session (its own live simulation, demo and message stream)."""
    return session_of(request)


def _live(request: Request) -> LiveLoop:
    """The viewer's live loop."""
    return session_of(request).live


def _status(request: Request) -> SimStatus:
    """Typed live status of the viewer's session."""
    requested = getattr(request.state, "requested_session", None)
    return SimStatus(**_state(request).status(_session(request), requested))


def _provenance(method: str, window: str, milliseconds: float | None = None, **parameters: Any) -> Provenance:
    """Provenance for a simulated-data result."""
    return Provenance(method=method, data_window=window, parameters=parameters, computation_ms=milliseconds)


def _require_simulator(live: LiveLoop) -> None:
    """Fault injection, scenarios and the guided demo exist only with the built-in simulator."""
    source = live.source_info
    if not source.has_simulator:
        raise HTTPException(
            status_code=409,
            detail=f"Not available: the live data comes from {source.description}, not the simulator. "
            "With real data, recommendations are advisory: apply them on the machine.",
        )


def _require_running(live: LiveLoop) -> None:
    """Risk-based results need recent normal running data."""
    if not live.history_is_usable():
        raise HTTPException(status_code=409, detail="The machine is stopped or just restarted; no risk estimate now.")


async def _run_heavy(
    state: AppState,
    function: Callable[[], ResultType],
    label: str,
    timeout_seconds: float = HEAVY_REQUEST_TIMEOUT_SECONDS,
) -> ResultType:
    """Run a heavy computation in a worker thread, with a concurrency limit and a timeout.

    Too many at once: 503 "busy". Too slow: 504. Python cannot stop a running thread, so a
    timed-out computation still finishes in the background; the client is told so.
    """
    if state.heavy_slots.locked():
        raise HTTPException(
            status_code=503, detail=f"The server is busy with other computations; retry the {label} in a few seconds."
        )
    async with state.heavy_slots:
        try:
            return await asyncio.wait_for(asyncio.to_thread(function), timeout=timeout_seconds)
        except TimeoutError as error:
            raise HTTPException(
                status_code=504,
                detail=f"The {label} took longer than {timeout_seconds:.0f} s, so the server stopped waiting "
                "(it may finish in the background). The server may be overloaded; retry shortly.",
            ) from error


def _check_intervention_limits(interventions: list[Intervention], domain: DomainSpec) -> None:
    """Lever settings must stay inside the lever's allowed range; percent changes inside fixed limits."""
    low_percent, high_percent = WHATIF_PERCENT_LIMITS
    for intervention in interventions:
        lever = domain.levers.get(intervention.variable)
        if intervention.change_type == "set" and lever is not None:
            if not lever.minimum <= intervention.value <= lever.maximum:
                raise HTTPException(
                    status_code=400,
                    detail=f"{intervention.variable} must be between {lever.minimum:g} and {lever.maximum:g}, "
                    f"got {intervention.value:g}",
                )
        if intervention.change_type == "percent" and not low_percent <= intervention.value <= high_percent:
            raise HTTPException(
                status_code=400,
                detail=f"A percent change must be between {low_percent:g}% and {high_percent:g}%, "
                f"got {intervention.value:g}%",
            )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Service status."""
    live = _live(request)
    return HealthResponse(
        status="ok",
        engine_fitted=live.engine.model is not None,
        live_running=live.running,
        step=live.step_count,
        scenario=live.scenario,
        data_source=live.source_info.kind,
        simulated=live.source_info.simulated_data,
    )


@router.get("/graph", response_model=GraphResponse)
def graph(request: Request) -> GraphResponse:
    """Causal graph with bootstrap confidence."""
    engine = _live(request).engine
    current = engine.get_graph()
    return GraphResponse(
        graph=current,
        provenance=Provenance(
            method=DISCOVERY_METHOD,
            data_window=f"most recent {current.window_steps} steps used for discovery",
            parameters={
                "tau_max": engine.settings.tau_max,
                "alpha": engine.settings.alpha,
                "bootstrap_resamples": engine.settings.bootstrap_resamples,
            },
            assumptions=engine.get_assumptions(),
        ),
    )


@router.get("/graph/correlation", response_model=GraphResponse)
def correlation_graph(request: Request) -> GraphResponse:
    """Plain lagged-correlation graph (for the Correlation vs Causation toggle)."""
    engine = _live(request).engine
    current = engine.get_correlation_graph()
    return GraphResponse(
        graph=current,
        provenance=Provenance(
            method="Lagged Pearson correlation",
            data_window=f"most recent {current.window_steps} training steps",
            parameters={"threshold": engine.settings.correlation_threshold},
            assumptions=["Correlation is not causation: edges include common causes and proxies."],
        ),
    )


@router.get("/graph/interventional-evidence", response_model=InterventionalEvidenceResponse)
def interventional_evidence_route(request: Request) -> InterventionalEvidenceResponse:
    """Natural experiments: logged setpoint changes as interventions, compared with the current graph.

    The event study runs on the training history (it does not depend on the graph, so it is cached);
    each request compares it with this session's current graph and model. With the simulator, a
    labelled validation part compares it with the true graph as well.
    """
    state = _state(request)
    live = _live(request)
    start = time.perf_counter()
    measurements, changes = state.lever_effects(live.domain.name)
    engine = live.engine
    evidence = interventional_evidence(measurements, changes, engine.get_graph(), engine.model)
    validation = None
    if live.simulator is not None:
        true_graph_edges = cast(list[dict[str, Any]], live.domain.true_graph()["edges"])
        true_edges = {(edge["cause"], edge["effect"]) for edge in true_graph_edges if edge["cause"] != edge["effect"]}

        def true_relation(lever: str, variable: str) -> str:
            if (lever, variable) in true_edges:
                return "direct_edge"
            reached, frontier = {lever}, [lever]
            while frontier:
                current = frontier.pop()
                for cause, effect in true_edges:
                    if cause == current and effect not in reached:
                        reached.add(effect)
                        frontier.append(effect)
            return "indirect_path" if variable in reached else "no_path"

        relations = {
            f"{pair.lever}|{pair.variable}": true_relation(pair.lever, pair.variable) for pair in evidence.pairs
        }
        true_direct = [pair for pair in evidence.pairs if relations[f"{pair.lever}|{pair.variable}"] == "direct_edge"]
        true_unlinked = [pair for pair in evidence.pairs if relations[f"{pair.lever}|{pair.variable}"] == "no_path"]
        validation = {
            "label": GROUND_TRUTH_LABEL,
            "true_relation": relations,
            "true_lever_edges": len(true_direct),
            "true_lever_edges_with_significant_effect": sum(
                pair.significant and pair.effect is not None for pair in true_direct
            ),
            "pairs_without_true_path": len(true_unlinked),
            "pairs_without_true_path_with_significant_effect": sum(pair.significant for pair in true_unlinked),
        }
    return InterventionalEvidenceResponse(
        evidence=evidence,
        validation=validation,
        provenance=Provenance(
            method=evidence.method,
            data_window=f"{len(live.models.training_data):,} training steps; "
            f"{sum(evidence.events_per_lever.values())} clean setpoint changes "
            f"({evidence.n_excluded_changes} of {evidence.n_candidate_changes} excluded as overlapping or disrupted)",
            parameters=evidence.settings,
            computation_ms=(time.perf_counter() - start) * 1000.0,
            assumptions=[
                "Around a clean setpoint change, nothing else moved the variable apart from its own trend and noise.",
                "Effects are totals within the window: slow effects can be missed, indirect paths can show effects.",
                "Compared with the current graph of this session and the fitted model's predicted direction.",
            ],
            ground_truth_available=live.simulator is not None,
            ground_truth_used=validation is not None,
        ),
    )


@router.get("/graph/edge/{cause}/{effect}", response_model=EdgeEvidenceResponse)
def edge_evidence(request: Request, cause: str, effect: str) -> EdgeEvidenceResponse:
    """Evidence for one causal edge: statistics and paired data points."""
    engine = _live(request).engine
    edge = next((e for e in engine.get_graph().edges if e.cause == cause and e.effect == effect), None)
    if edge is None:
        raise HTTPException(status_code=404, detail=f"No causal edge {cause} -> {effect} in the current graph")
    confidence = next((c for c in engine.get_edge_confidences() if c.cause == cause and c.effect == effect), None)
    source = engine.failure_history if engine.window and effect == engine.window.outcome else engine.window
    assert source is not None
    rows = np.arange(edge.lag, source.n_rows)
    rows = rows[~source.row_mask[rows] & ~source.row_mask[rows - edge.lag]]
    rows = np.random.default_rng(0).choice(rows, size=min(SCATTER_POINTS, rows.size), replace=False)
    x_values = source.values[rows - edge.lag, source.index_of(cause)]
    if effect == source.outcome and source.outcome_values is not None:
        y_values = source.outcome_values[rows]
    else:
        y_values = source.values[rows, source.index_of(effect)]
    return EdgeEvidenceResponse(
        edge=edge,
        confidence=confidence,
        points=[(float(x), float(y)) for x, y in zip(x_values, y_values, strict=True)],
        x_label=f"{cause}(t-{edge.lag})",
        y_label=f"{effect}(t)",
        provenance=_provenance(DISCOVERY_METHOD, f"{rows.size} sampled rows of the discovery data", lag=edge.lag),
    )


@router.post("/whatif", response_model=WhatIfResponse)
async def what_if(request: Request, body: WhatIfRequest) -> WhatIfResponse:
    """Simulate interventions from the live machine's current state."""
    state = _state(request)
    _check_intervention_limits(body.interventions, _live(request).domain)
    live = _live(request)

    def compute() -> tuple[Any, Any]:
        with live.lock:
            _require_running(live)
        engine, history = live.snapshot()
        result = engine.what_if(body.interventions, history, body.horizon, body.n_rollouts, None, body.noise_scale)
        return history, result

    try:
        history, result = await _run_heavy(state, compute, "what-if simulation")
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return WhatIfResponse(
        result=result,
        provenance=Provenance(
            method="Monte Carlo rollouts of the fitted causal model under do-interventions",
            data_window=f"last {len(history)} live steps as starting state",
            computation_ms=result.computation_ms,
            parameters={"horizon": result.horizon, "n_rollouts": result.n_rollouts},
            assumptions=result.assumptions,
        ),
    )


@router.get("/root-cause", response_model=RootCauseResponse)
async def root_cause(request: Request) -> RootCauseResponse:
    """Ranked causal paths for the current risk, plus symptoms."""
    state = _state(request)
    live = _live(request)

    def compute() -> Any:
        with live.lock:
            _require_running(live)
        engine, history = live.snapshot()
        return engine.root_cause(history)

    result = await _run_heavy(state, compute, "root-cause analysis")
    return RootCauseResponse(
        result=result,
        provenance=Provenance(
            method="Steady-state gains of the fitted equations along causal paths to failure",
            data_window="current live state versus the median of the fitted window",
            computation_ms=result.computation_ms,
            assumptions=[
                "Linearized contributions; accumulators such as tool wear start paths.",
                "Symptoms: correlated with failure soon but no causal path in the discovered graph.",
            ],
        ),
    )


@router.get("/incident-report")
async def incident_report(
    request: Request,
    alert: int = Query(..., ge=0),
    report_format: Literal["md", "pdf"] = Query("md", alias="format"),
) -> Response:
    """One-click incident report for a risk or confirmed drift alert of this session (Markdown or PDF)."""
    state = _state(request)
    live = _live(request)

    def compute() -> tuple[str, str]:
        return build_incident_report(live, alert)

    try:
        stem, markdown = await _run_heavy(state, compute, "incident report")
    except IncidentReportError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if report_format == "pdf":
        content = await asyncio.to_thread(markdown_to_pdf, markdown)
        return Response(
            content=content,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{stem}.pdf"'},
        )
    return Response(
        content=markdown.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}.md"'},
    )


@router.get("/assistant/status")
def assistant_status(request: Request) -> dict[str, Any]:
    """Whether a language model is configured for "Ask the Twin" (never reveals the key)."""
    client = _state(request).assistant_client
    return {
        "model_configured": client is not None,
        "provider": "Groq" if client is not None else None,
        "model": None if client is None else client.model,
        "note": (
            "Questions and the twin's tool results for them are sent to Groq; nothing else."
            if client is not None
            else "No language model is configured: answers come from fixed templates; nothing leaves this server."
        ),
    }


@router.post("/assistant/ask", response_model=AssistantAnswer)
async def assistant_ask(request: Request, body: AssistantRequest) -> AssistantAnswer:
    """Answer a question about the twin using only the twin's own functions (see api/assistant.py)."""
    state = _state(request)
    session = _session(request)
    if not state.assistant_limits.allow(session.session_id):
        raise HTTPException(status_code=429, detail="Too many questions in the last minute; try again shortly.")
    # Tools that need recent running data report that in their result; other questions still work.
    return await ask(body.question.strip(), TwinTools(state, session.live), state.assistant_client)


@router.get("/dose-response", response_model=DoseResponseResponse)
async def dose_response_route(
    request: Request, target: float = Query(OPTIMIZER_TARGET_RISK, gt=0, lt=1)
) -> DoseResponseResponse:
    """Predicted risk against each lever's percent change at the current state (the optimizer's grid)."""
    state = _state(request)
    live = _live(request)

    def compute() -> DoseResponse:
        with live.lock:
            _require_running(live)
        engine, history = live.snapshot()
        return dose_response(engine, history.to_numpy(dtype=float), target_risk=target, domain=live.domain)

    result = await _run_heavy(state, compute, "dose-response curves")
    return DoseResponseResponse(
        dose_response=result,
        provenance=Provenance(
            method="The optimizer's single-lever grid (2% steps up to each lever's largest allowed change), each "
            "point scored by the batched what-if engine with the optimizer's search seed and rollouts",
            data_window="current live state",
            computation_ms=result.computation_ms,
            parameters={"target_risk": target, "horizon_steps": result.horizon_steps, "rule": result.selection_rule},
            assumptions=[
                "One lever changes at a time; every other lever stays as it is now.",
                "Each point equals the matching row of the optimizer's candidate table.",
            ],
        ),
    )


@router.get("/recommend", response_model=RecommendResponse)
async def recommendation(
    request: Request, target: float = Query(OPTIMIZER_TARGET_RISK, gt=0, lt=1)
) -> RecommendResponse:
    """The cheapest intervention that brings predicted risk below the target, with the full search table."""
    state = _state(request)
    live = _live(request)

    def compute() -> tuple[Any, Any]:
        with live.lock:
            _require_running(live)
        return live.recommend_now(target)

    result, baseline_actions = await _run_heavy(state, compute, "recommendation search")
    domain = live.domain
    maintenance = f" and a {domain.maintenance.label}" if domain.maintenance is not None else ""
    baseline_note = (
        "Baselines, shown for contrast, all from the same XGBoost failure predictor: B1 maps the top SHAP "
        "feature to an engineer's action (vibration -> damping); B2 blames the top SHAP feature among the "
        "levers and tool wear; B3 (the main comparison) scores this same candidate search with XGBoost, "
        "changing only the lever values in its feature row."
        if domain.name == "cnc"
        else "Baseline, shown for contrast: B3 (predict-then-optimize) scores this same candidate search with an "
        "XGBoost failure predictor trained on this domain, changing only the lever values in its feature row. "
        "B1 and B2 need a feature-to-action mapping that exists only for the spindle."
    )
    return RecommendResponse(
        recommendation=result,
        baseline_action=baseline_actions[MAIN_BASELINE],
        baseline_actions=baseline_actions,
        main_baseline=MAIN_BASELINE,
        baseline_labels=dict(BASELINE_METHOD_LABELS),
        provenance=Provenance(
            method=f"Grid search over single levers (2% steps), lever pairs (5% steps){maintenance}, scored by "
            "the batched what-if engine; top 5 re-checked with independent noise",
            data_window="current live state",
            computation_ms=result.search_ms,
            parameters={"target_risk": target, "n_candidates": result.n_candidates},
            assumptions=["Costs are illustrative units.", baseline_note],
        ),
    )


@router.post("/apply", response_model=ActionResponse)
def apply(request: Request) -> ActionResponse:
    """Apply the latest recommendation to the live simulator."""
    live = _live(request)
    _require_simulator(live)
    try:
        applied = live.apply_recommendation()
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return ActionResponse(ok=True, message="Recommendation applied", details=applied, status=_status(request))


def _fault_action(request: Request, body: FaultRequest, inject: bool) -> ActionResponse:
    """Inject or clear a fault."""
    live = _live(request)
    _require_simulator(live)
    if body.fault not in live.domain.faults:
        raise HTTPException(status_code=400, detail=f"Unknown fault. Known: {list(live.domain.faults)}")
    live.set_fault(body.fault, inject)
    verb = "Injected" if inject else "Cleared"
    get_activity_logger().log("fault", f"{verb} fault {body.fault}")
    return ActionResponse(ok=True, message=f"{verb} {body.fault}", status=_status(request))


@router.post("/inject-fault", response_model=ActionResponse)
def inject_fault(request: Request, body: FaultRequest) -> ActionResponse:
    """Inject a structural fault into the live simulator."""
    return _fault_action(request, body, True)


@router.post("/clear-fault", response_model=ActionResponse)
def clear_fault(request: Request, body: FaultRequest) -> ActionResponse:
    """Clear a structural fault."""
    return _fault_action(request, body, False)


@router.post("/scenario", response_model=ActionResponse)
def scenario(request: Request, body: ScenarioRequest) -> ActionResponse:
    """Switch the live scenario."""
    live = _live(request)
    _require_simulator(live)
    if body.scenario not in live.domain.scenarios:
        raise HTTPException(status_code=400, detail=f"Unknown scenario. Known: {list(live.domain.scenarios)}")
    live.switch_scenario(body.scenario)
    return ActionResponse(ok=True, message=f"Switched to {body.scenario}", status=_status(request))


@router.post("/sim/control", response_model=ActionResponse)
async def sim_control(request: Request, body: SimControlRequest) -> ActionResponse:
    """Pause, resume, set speed, step, reset, or release all interventions (on the viewer's simulation)."""
    state = _state(request)
    live = _live(request)
    if body.action == "pause":
        live.running = False
    elif body.action == "resume":
        live.running = True
    elif body.action == "speed":
        if body.value is None or not 0.1 <= body.value <= 200:
            raise HTTPException(status_code=400, detail="speed needs a value between 0.1 and 200 steps per second")
        live.steps_per_second = body.value
    elif body.action == "step":
        n_steps = int(body.value or 1)
        if not 1 <= n_steps <= SIM_STEP_MAX:
            raise HTTPException(status_code=400, detail=f"step needs 1 to {SIM_STEP_MAX} steps")
        await _run_heavy(state, lambda: live.advance(n_steps, fast=n_steps > 10), f"{n_steps}-step run")
    elif body.action == "reset":
        live.running = False
        await asyncio.to_thread(live.reset, LIVE_SEED, "normal")
    elif body.action == "release":
        _require_simulator(live)
        live.release_all()
    return ActionResponse(ok=True, message=f"{body.action} done", status=_status(request))


@router.post("/demo/start")
async def demo_start(request: Request) -> dict[str, Any]:
    """Start the guided demo (fixed seed) on the viewer's simulation and play the first beat."""
    session = _session(request)
    _require_simulator(session.live)
    if session.demo_lock.locked():
        raise HTTPException(status_code=409, detail="A demo beat is still running; wait for it to finish.")
    if not session.live.domain.demo_available:
        raise HTTPException(
            status_code=409,
            detail=f"The guided demo is written for the CNC spindle; this simulation shows the "
            f"{session.live.domain.label.lower()}. Switch the domain to CNC spindle to play it.",
        )
    async with session.demo_lock:
        session.live.running = False
        try:
            return await asyncio.to_thread(session.demo.start)
        except DemoUnavailableError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/demo/next")
async def demo_next(request: Request) -> dict[str, Any]:
    """Play the next demo beat."""
    session = _session(request)
    _require_simulator(session.live)
    if session.demo.position < 0:
        raise HTTPException(status_code=409, detail="Start the demo first with /demo/start")
    if session.demo_lock.locked():
        raise HTTPException(status_code=409, detail="A demo beat is still running; wait for it to finish.")
    async with session.demo_lock:
        return await asyncio.to_thread(session.demo.next)


def _domain_summary(domain: DomainSpec, current: str) -> dict[str, Any]:
    """What the UI shows about a domain in the domain selector."""
    return {
        "name": domain.name,
        "label": domain.label,
        "description": domain.description,
        "outcome_label": domain.outcome_label,
        "symptom": domain.symptom,
        "levers": list(domain.lever_names),
        "demo_available": domain.demo_available,
        "current": domain.name == current,
    }


@router.get("/domains")
def domains(request: Request) -> dict[str, Any]:
    """The simulated domains this session can show, and which one it shows now."""
    live = _live(request)
    return {
        "current": live.domain.name,
        "can_switch": live.source_factory is None,
        "domains": [_domain_summary(domain, live.domain.name) for domain in DOMAINS.values()],
    }


@router.post("/domain", response_model=ActionResponse)
async def set_domain(request: Request, body: DomainRequest) -> ActionResponse:
    """Switch this session's simulation to another domain (a fresh run with that domain's trained models).

    The first switch to the cloud service loads its models from the cache, or trains them (about half a minute).
    """
    state = _state(request)
    session = _session(request)
    live = session.live
    try:
        domain = get_domain(body.domain)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if session.demo_lock.locked():
        raise HTTPException(status_code=409, detail="A demo beat is still running; wait for it to finish.")

    def switch() -> None:
        live.set_domain(domain, state.models_for(domain.name))

    try:
        await _run_heavy(state, switch, f"switch to the {domain.label.lower()}")
    except SimulatorRequiredError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    session.demo.position = -1  # a demo in progress belonged to the previous run
    session.demo.results = []
    get_activity_logger().log("domain", f"Switched the simulation to the {domain.label.lower()}")
    return ActionResponse(ok=True, message=f"Now simulating the {domain.label.lower()}", status=_status(request))


@router.get("/cloud-results")
def cloud_results(request: Request) -> dict[str, Any]:
    """The second domain's cached check: graph recovery and the smaller benchmark (scripts/run_cloud.py)."""
    _state(request)
    if not CLOUD_RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="No cloud results; run scripts/run_cloud.py")
    return json.loads(CLOUD_RESULTS_PATH.read_text())


@router.get("/benchmark")
def benchmark(request: Request) -> dict[str, Any]:
    """Cached Correlation Trap benchmark results."""
    state = _state(request)
    if not BENCHMARK_RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="No cached benchmark; run POST /benchmark/run")
    results = json.loads(BENCHMARK_RESULTS_PATH.read_text())
    return {
        **results,
        "running": state.benchmark_running,
        "provenance": _provenance(
            "CausalTwin optimizer vs three XGBoost baselines (B1 naive SHAP, B2 actionable SHAP, B3 "
            "predict-then-optimize, the main comparison), all applied in forks of the real simulator",
            f"{results.get('n_cases')} high-risk situations",
            ground_truth="simulator",
        ).model_dump()
        | {"ground_truth_used": True},
    }


@router.post("/benchmark/run")
async def benchmark_run(
    request: Request, situations_per_scenario: int | None = Query(None, ge=1, le=10)
) -> dict[str, Any]:
    """Run the benchmark in the background; progress arrives as "benchmark_progress" messages.

    A smaller `situations_per_scenario` gives a quick run that is not written to the cache.
    """
    state = _state(request)
    if not state.runtime.allow_benchmark_run:
        raise HTTPException(
            status_code=403,
            detail=f"Re-running the benchmark is disabled on this server ({ALLOW_BENCHMARK_RUN_ENV}=0) to keep the "
            "public demo responsive. The cached results are shown; run it locally to reproduce them.",
        )
    if state.benchmark_running:
        raise HTTPException(status_code=409, detail="A benchmark is already running")
    state.benchmark_running = True
    quick = situations_per_scenario is not None

    def progress(done: int, total: int, message: str) -> None:
        state.benchmark_progress = {"done": done, "total": total, "message": message}
        state.sessions.broadcast_all("benchmark_progress", state.benchmark_progress)

    async def job() -> None:
        set_log_session(None)  # the benchmark is global: its log entries go to every viewer
        try:
            kwargs: dict[str, Any] = {"progress": progress}
            if quick:
                kwargs.update(per_scenario=situations_per_scenario, seeds_per_situation=2, output_path=None)
            results = await asyncio.to_thread(run_benchmark, state.models, **kwargs)
            state.last_benchmark_run = results
            state.sessions.broadcast_all(
                "benchmark_done", {"n_cases": results["n_cases"], "summary": results["summary"], "cached": not quick}
            )
        finally:
            state.benchmark_running = False

    asyncio.create_task(job())
    return {"started": True, "quick": quick}


@router.get("/validation")
def validation(request: Request) -> dict[str, Any]:
    """Phase 2 validation results against simulator ground truth."""
    _state(request)
    if not VALIDATION_RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="No validation results; run scripts/run_validation.py")
    return json.loads(VALIDATION_RESULTS_PATH.read_text())


@router.get("/model-cards", response_model=ModelCardsResponse)
def model_cards(request: Request) -> ModelCardsResponse:
    """Fitted equations with held-out accuracy."""
    engine = _live(request).engine
    return ModelCardsResponse(
        cards=engine.get_model_cards(),
        provenance=Provenance(
            method="Ridge regression per variable on its discovered causes; logistic regression for failure",
            data_window="discovery window (linear) and failure history (logistic); R squared / AUC on the final 20%",
            parameters={"ridge_penalty": engine.settings.ridge_penalty},
            assumptions=engine.get_assumptions(),
        ),
    )


@router.get("/metrics")
def metrics(request: Request) -> dict[str, Any]:
    """Pipeline timings, counts, and the status of the viewer's session."""
    state = _state(request)
    session = _session(request)
    timings: dict[str, float] = {}
    for entry in get_activity_logger().entries(session=session.session_id):
        if entry.duration_ms is not None:
            timings[entry.step_name] = entry.duration_ms
    live = session.live
    return {
        "latest_step_durations_ms": timings,
        "counts": {
            "steps": live.step_count,
            "events": len(live.events),
            "alerts": len(live.alerts),
            "drift_alerts": sum(1 for a in live.alerts if a.get("kind") == "drift"),
            "recommendations_applied": len(live.applied),
            "requests_served": state.requests_served,
            "websocket_clients": len(session.hub.clients),
            "websocket_clients_all_simulations": sum(item.viewers for item in state.sessions.all_sessions()),
            "private_simulations": state.sessions.private_count,
            "messages_sent": session.hub.sent_counts,
        },
        "status": _status(request).model_dump(),
        "benchmark": {"running": state.benchmark_running, "progress": state.benchmark_progress},
        "training": {"seconds": live.models.training_seconds, **live.models.details},
    }


@router.get("/logs")
def logs(
    request: Request,
    limit: int = Query(100, ge=1, le=5000),
    routine: Literal["include", "exclude", "only"] = "include",
) -> list[dict[str, Any]]:
    """Most recent activity log entries of the viewer's session, plus the global ones.

    `routine` controls the live loop's per-step risk estimates: "include" (default),
    "exclude" them, or return "only" them.
    """
    entries = get_activity_logger().entries(routine, session=_session(request).session_id)
    return [entry.model_dump() for entry in entries[-limit:]]


@router.get("/data/recent")
def data_recent(request: Request, n: int = Query(200, ge=1, le=5000)) -> dict[str, Any]:
    """The most recent live rows (simulated)."""
    rows = _live(request).buffer.dataframe(n)
    return {"simulated": True, "rows": json.loads(rows.to_json(orient="records"))}


@router.get("/data/export")
def data_export(request: Request) -> Response:
    """CSV download of the live buffer (simulated data)."""
    frame = _live(request).buffer.dataframe()
    return Response(
        content=frame.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=causaltwin_simulated_live_data.csv"},
    )


@router.get("/data/quality")
def data_quality(request: Request) -> dict[str, Any]:
    """Data quality report of the live buffer."""
    live = _live(request)
    frame = live.buffer.dataframe()
    variables = live.domain.measured_variables if live.simulator is not None else MEASURED_VARIABLES
    report = data_quality_report(frame, [name for name in variables if name in frame])
    return {"simulated": True, "rows": len(frame), "columns": [item.model_dump() for item in report]}


@router.post("/byod/upload", response_model=ByodResponse)
async def byod_upload(
    request: Request,
    file: UploadFile = File(...),
    roles: str = Form(...),
    time_column: str | None = Form(None),
    failure_model: str = Form(FAILURE_MODEL_KIND),
) -> ByodResponse:
    """Bring Your Own Data: run discovery and fitting on an uploaded CSV.

    `failure_model` is "linear" (default) or "spline" (a curve per discovered cause, for threshold-type failures).
    """
    state = _state(request)
    if failure_model not in FAILURE_MODEL_KINDS:
        raise HTTPException(status_code=400, detail=f"failure_model must be one of {list(FAILURE_MODEL_KINDS)}")
    try:
        column_roles = json.loads(roles)
        assert isinstance(column_roles, dict)
    except (json.JSONDecodeError, AssertionError) as error:
        raise HTTPException(status_code=400, detail='roles must be a JSON object such as {"temp": "sensor"}') from error
    if len(column_roles) > BYOD_MAX_COLUMNS:
        raise HTTPException(status_code=400, detail=f"At most {BYOD_MAX_COLUMNS} columns can be analysed at once.")
    content = await file.read(BYOD_MAX_UPLOAD_BYTES + 1)
    if len(content) > BYOD_MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"The file is larger than {BYOD_MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    if content.count(b"\n") > BYOD_MAX_ROWS + 1:
        raise HTTPException(
            status_code=413,
            detail=f"The file has more than {BYOD_MAX_ROWS:,} rows; upload a shorter or down-sampled extract.",
        )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.csv"
        path.write_bytes(content)
        try:
            data, report = load_csv(path, column_roles, time_column)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    start = time.perf_counter()
    if report.time_column and report.time_column != "timestamp":
        data = data.rename(columns={report.time_column: "timestamp"})
    time_series = report.time_column is not None
    used_roles = {column: role for column, role in report.column_roles.items()}
    quality = [item.model_dump() for item in data_quality_report(data, [c for c in used_roles if c in data])]
    engine = CausalTwinEngine(
        EngineSettings(discovery_backend="numpy", bootstrap_resamples=BOOTSTRAP_RESAMPLES, failure_model=failure_model)
    )
    notes = [UPLOADED_NOTE]
    graph, cards = None, []
    evidence = None
    try:
        await _run_heavy(
            state,
            lambda: engine.fit(data, used_roles, time_series),
            "analysis of the uploaded data",
            BYOD_REQUEST_TIMEOUT_SECONDS,
        )
        graph, cards = engine.get_graph(), engine.get_model_cards()
        state.byod_engine = engine
        notes += graph.notes
        if time_series:
            # Step changes of the control columns are interventions: check the discovered graph against them.
            evidence = evidence_for_engine_data(data, used_roles, graph, engine.model)
            if evidence is not None:
                notes.append(
                    f"Natural experiments: {sum(evidence.events_per_lever.values())} clean step changes of the control "
                    f"columns; {evidence.counts['verified']} of {evidence.counts['direct_edges']} lever edges verified."
                )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        notes.append(f"Causal analysis could not run on this data: {error}")
    elapsed = (time.perf_counter() - start) * 1000
    return ByodResponse(
        validation_report=report.model_dump(),
        quality=quality,
        graph=graph,
        model_cards=cards,
        interventional_evidence=evidence,
        mode="time_series" if time_series else "tabular",
        notes=notes,
        provenance=Provenance(
            method=DISCOVERY_METHOD if time_series else "PCMCIplus at tau_max = 0 (tabular mode)",
            data_window=f"{report.n_rows} uploaded rows",
            computation_ms=elapsed,
            assumptions=engine.get_assumptions() if engine.model is not None else [],
            data_source="uploaded",
            ground_truth_available=False,
        ),
    )


@router.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    """Live message stream of one session: sensor_frame, risk_update, event, alert, log, graph_update, demo.

    The session comes from the `session` query parameter (browsers cannot set WebSocket headers);
    benchmark messages go to every session.
    """
    state: AppState = websocket.app.state.causaltwin
    requested = requested_session_id(websocket)
    session = await state.sessions.resolve(requested)
    await websocket.accept()
    queue = session.hub.register()
    state.sessions.viewer_connected(requested, session)
    try:
        hello = state.status(session, requested)
        await websocket.send_json({"type": "hello", "time": time.time(), "data": hello})
        while True:
            message = await queue.get()
            await websocket.send_json(message)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        session.hub.unregister(queue)
        state.sessions.viewer_disconnected(requested, session)
