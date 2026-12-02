"""The second domain (Phase 7, task C5): the cloud simulator, its domain spec, the twin on it, and the API switch."""

import json
import warnings
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from causaltwin.api.app import create_app
from causaltwin.api.runtime import RuntimeSettings
from causaltwin.config import (
    CLOUD_FAULT_NAMES,
    CLOUD_LEVER_COSTS,
    CLOUD_LEVER_NAMES,
    CLOUD_MEASURED_VARIABLES,
    CLOUD_RESULTS_PATH,
    LEVER_COSTS,
    LEVER_NAMES,
    MAIN_BASELINE,
    SESSION_HEADER,
    TOOL_CHANGE_COST,
)
from causaltwin.domains import CLOUD_DOMAIN, CNC_DOMAIN, DOMAINS, get_domain
from causaltwin.intelligence.cloud_twin import train_cloud_models
from causaltwin.intelligence.optimizer import build_candidates, recommend
from causaltwin.intelligence.training import TrainedModels, train_models
from causaltwin.simulator.cloud import (
    CLOUD_SCENARIOS,
    CLOUD_TRUE_EDGES,
    CloudSimulator,
    build_cloud_simulator,
    compute_outage_hazard,
)

warnings.filterwarnings("ignore")
VIEWER = "cloud-viewer-0001"


@pytest.fixture(scope="module")
def cloud_models() -> TrainedModels:
    """The cloud twin and its baseline (from the cache when it is current)."""
    return train_cloud_models()


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
def test_simulator_is_reproducible_and_forks_repeat_the_future() -> None:
    """The same seed gives the same run; a fork without a new seed repeats the original exactly."""
    first = build_cloud_simulator("traffic_spike", 600, seed=5)
    second = build_cloud_simulator("traffic_spike", 600, seed=5)
    first.run(300)
    second.run(300)
    assert first.get_sensor_dataframe().equals(second.get_sensor_dataframe())
    fork = first.fork()
    first.run(100)
    fork.run(100)
    columns = list(CLOUD_MEASURED_VARIABLES)
    assert np.allclose(first.get_sensor_dataframe()[columns].tail(100), fork.get_sensor_dataframe()[columns])


def test_log_volume_is_a_symptom_in_the_simulator() -> None:
    """Forcing log volume changes no other variable and not the outage hazard (it causes nothing)."""
    simulator = build_cloud_simulator("normal", 600, seed=7)
    simulator.run(200)
    untouched = simulator.fork()
    forced = simulator.fork()
    forced.intervene("log_volume", 50.0)
    untouched.run(60)
    forced.run(60)
    others = [name for name in CLOUD_MEASURED_VARIABLES if name != "log_volume"]
    assert np.allclose(untouched.get_sensor_dataframe()[others], forced.get_sensor_dataframe()[others])
    assert np.allclose(
        untouched.get_ground_truth_dataframe()["true_hazard"], forced.get_ground_truth_dataframe()["true_hazard"]
    )
    assert np.allclose(forced.get_sensor_dataframe()["log_volume"], 50.0, atol=6.0)  # forced value plus reading noise


def test_levers_act_through_the_true_chain() -> None:
    """More replicas lower CPU (after 2 steps), then queue, latency, errors and the outage hazard."""
    simulator = build_cloud_simulator("normal", 600, seed=11)
    simulator.run(200)
    base, more = simulator.fork(), simulator.fork()
    more.intervene("replica_count", 16.0)
    base.run(40)
    more.run(40)
    base_data, more_data = base.get_sensor_dataframe(), more.get_sensor_dataframe()
    assert np.allclose(base_data["cpu_util"].iloc[:2], more_data["cpu_util"].iloc[:2])  # lag 2 (warm-up)
    for name in ("cpu_util", "queue_depth", "latency_ms", "error_rate"):
        assert more_data[name].iloc[-10:].mean() < base_data[name].iloc[-10:].mean(), name
    assert more.get_ground_truth_dataframe()["true_hazard"].iloc[-10:].mean() < (
        base.get_ground_truth_dataframe()["true_hazard"].iloc[-10:].mean()
    )
    assert compute_outage_hazard(2.0, simulator.config) > compute_outage_hazard(1.0, simulator.config)


def test_outages_stop_the_service_and_the_restart_is_a_regime_break() -> None:
    """After an outage the service is down for a while, then a maintenance event marks the restart."""
    simulator = CloudSimulator(seed=3)
    simulator.intervene("error_rate", 3.0)  # far above the hazard threshold: an outage comes quickly
    simulator.run(200)
    sensors = simulator.get_sensor_dataframe()
    events = simulator.get_event_dataframe()
    assert sensors["failure"].sum() >= 1
    assert (sensors["machine_running"] == 0).any()
    assert {"failure", "maintenance"} <= set(events["event_type"])


def test_faults_and_scenarios() -> None:
    """Known faults change the structure; unknown names are rejected; every scenario builds."""
    for name in CLOUD_SCENARIOS:
        build_cloud_simulator(name, 100, seed=1).run(10)
    simulator = CloudSimulator(seed=2)
    for fault in CLOUD_FAULT_NAMES:
        simulator.inject_fault(fault)
    assert simulator.active_faults == set(CLOUD_FAULT_NAMES)
    with pytest.raises(ValueError):
        simulator.inject_fault("coolant_filter_clog")
    with pytest.raises(ValueError):
        simulator.replace_tool()


def test_true_graph_lists_the_chain_and_no_edge_out_of_log_volume() -> None:
    """The documented true graph: the full chain to failure, and log volume causes nothing."""
    cross = {(e["cause"], e["effect"]) for e in CLOUD_TRUE_EDGES if e["edge_type"] == "cross"}
    chain = ["request_rate", "cpu_util", "queue_depth", "latency_ms", "error_rate", "failure"]
    assert all((cause, effect) in cross for cause, effect in zip(chain, chain[1:], strict=False))
    assert not any(cause == "log_volume" for cause, _ in cross)
    assert {("cache_hit_rate", "cpu_util"), ("replica_count", "cpu_util")} <= cross


# ---------------------------------------------------------------------------
# Domains and the optimizer
# ---------------------------------------------------------------------------
def test_domain_specs_come_from_the_config() -> None:
    """Each domain's levers, ranges and costs are the config's; only the spindle has a maintenance action."""
    assert set(DOMAINS) == {"cnc", "cloud"} and get_domain() is CNC_DOMAIN
    assert CNC_DOMAIN.lever_names == LEVER_NAMES and CLOUD_DOMAIN.lever_names == CLOUD_LEVER_NAMES
    for name, cost in LEVER_COSTS.items():
        assert CNC_DOMAIN.levers[name].cost_per_pct == cost.cost_per_pct
    for name, cost in CLOUD_LEVER_COSTS.items():
        assert CLOUD_DOMAIN.levers[name].cost_per_pct == cost.cost_per_pct
    assert CNC_DOMAIN.maintenance is not None and CNC_DOMAIN.maintenance.cost == TOOL_CHANGE_COST
    assert CLOUD_DOMAIN.maintenance is None
    with pytest.raises(ValueError):
        get_domain("submarine")


def test_cloud_candidates_use_only_cloud_levers_and_costs() -> None:
    """The cloud search has single-lever and pair candidates only (no tool change), costed by the cloud costs."""
    current = {"cache_hit_rate": 70.0, "replica_count": 8.0}
    candidates = build_candidates(current, list(CLOUD_LEVER_NAMES), CLOUD_DOMAIN)
    assert not any(candidate.tool_change for candidate in candidates)
    for candidate in candidates[1:]:
        expected = sum(CLOUD_LEVER_COSTS[c.lever].cost_per_pct * abs(c.change_pct) for c in candidate.changes)
        assert candidate.cost == pytest.approx(expected)
        assert {change.lever for change in candidate.changes} <= set(CLOUD_LEVER_NAMES)
    spindle = build_candidates({"load_pct": 70.0, "spindle_speed": 3000.0}, ["load_pct", "spindle_speed"])
    assert spindle[-1].tool_change  # the spindle keeps its tool change


def test_twin_recommends_on_the_cloud_service(cloud_models: TrainedModels) -> None:
    """The unchanged engine and optimizer on the cloud twin: a lever recommendation with cloud side effects."""
    engine = cloud_models.engine
    model = engine._require_fitted()
    assert {"cpu_util", "queue_depth", "latency_ms", "error_rate", "log_volume"} <= set(model.variables)
    simulator = build_cloud_simulator("cache_degradation", 4000, seed=9301)
    simulator.run(1500)  # the cache ceiling has dropped by now; risk is raised
    history = simulator.get_sensor_dataframe()[model.variables].tail(model.max_lag + 1).to_numpy(dtype=float)
    result = recommend(engine, history, domain=CLOUD_DOMAIN)
    assert not result.tool_change and result.n_candidates > 100
    assert {change.lever for change in result.changes} <= set(CLOUD_LEVER_NAMES)
    if result.changes:
        assert all(effect.split(":")[0] in CLOUD_LEVER_NAMES for effect in result.side_effects)
    assert result.search_ms < 1000.0  # the recommendation budget


# ---------------------------------------------------------------------------
# The committed results (scripts/run_cloud.py)
# ---------------------------------------------------------------------------
def test_cloud_results_are_consistent_with_their_cases() -> None:
    """Every summary number in cloud_results.json follows from its listed cases."""
    results = json.loads(CLOUD_RESULTS_PATH.read_text())
    cases = results["cases"]
    assert results["n_cases"] == len(cases) > 0
    for method in ("causaltwin", MAIN_BASELINE):
        outcomes = [case["causaltwin"] if method == "causaltwin" else case["baselines"][method] for case in cases]
        assert results["summary"][method]["n_success"] == sum(item["success"] for item in outcomes)
        assert all(
            item["success"] == (item["true_risk_after"] <= results["settings"]["target_risk"]) for item in outcomes
        )
    wins = {winner: sum(case["winner"] == winner for case in cases) for winner in {c["winner"] for c in cases}}
    assert results["summary"]["wins"] == wins
    assert all(case["true_risk_no_action"] >= results["settings"]["min_true_risk"] for case in cases)
    recovery = results["graph_recovery"]["with_failure"]
    assert recovery["n_true_edges"] == sum(1 for e in CLOUD_TRUE_EDGES if e["edge_type"] == "cross")
    assert results["symptom_check"]["symptom"] == "log_volume"


# ---------------------------------------------------------------------------
# API: a session switches domain
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """An app with room for one private simulation."""
    runtime = RuntimeSettings(
        cors_origins=("http://localhost:3000",),
        cors_origin_regex=None,
        autostart=False,
        discovery_jobs=1,
        allow_benchmark_run=False,
        max_sessions=1,
    )
    app = create_app(models=train_models(), autostart=False, runtime=runtime)
    with TestClient(app) as test_client:
        yield test_client


def test_a_session_switches_to_the_cloud_service_and_back(client: TestClient) -> None:
    """Levers, graph, faults, true graph and recommendations follow the session's domain; others are unaffected."""
    headers = {SESSION_HEADER: VIEWER}
    listing = client.get("/domains", headers=headers).json()
    assert listing["current"] == "cnc" and {d["name"] for d in listing["domains"]} == {"cnc", "cloud"}
    assert client.post("/domain", json={"domain": "submarine"}, headers=headers).status_code == 400
    switched = client.post("/domain", json={"domain": "cloud"}, headers=headers)
    assert switched.status_code == 200 and switched.json()["status"]["domain"] == "cloud"
    config = client.get("/config", headers=headers).json()
    assert set(config["levers"]) == set(CLOUD_LEVER_NAMES) and config["faults"] == list(CLOUD_FAULT_NAMES)
    assert config["optimizer"]["tool_change_cost"] is None and config["demo_beats"] == []
    nodes = {node["name"] for node in client.get("/graph", headers=headers).json()["graph"]["nodes"]}
    assert "cpu_util" in nodes and "bearing_temp" not in nodes
    true_graph = client.get("/validation/true-graph", headers=headers).json()
    assert any(edge["cause"] == "error_rate" and edge["effect"] == "failure" for edge in true_graph["edges"])
    assert client.post("/inject-fault", json={"fault": "coolant_filter_clog"}, headers=headers).status_code == 400
    assert client.post("/inject-fault", json={"fault": "noisy_neighbor"}, headers=headers).status_code == 200
    assert client.post("/demo/start", headers=headers).status_code == 409
    client.post("/sim/control", json={"action": "step", "value": 20}, headers=headers)
    whatif = client.post(
        "/whatif",
        json={"interventions": [{"variable": "replica_count", "change_type": "percent", "value": 20}]},
        headers=headers,
    )
    assert whatif.status_code == 200
    recommendation = client.get("/recommend", headers=headers).json()
    assert set(recommendation["baseline_actions"]) == {MAIN_BASELINE}
    assert not recommendation["recommendation"]["tool_change"]
    frame_variables = set(client.get("/data/recent?n=1", headers=headers).json()["rows"][0])
    assert "cpu_util" in frame_variables
    evidence = client.get("/graph/interventional-evidence", headers=headers).json()
    assert {pair["lever"] for pair in evidence["evidence"]["pairs"]} <= set(CLOUD_LEVER_NAMES)
    assert client.get("/cloud-results").status_code == 200
    # The shared simulation (no session id) still shows the spindle.
    assert client.get("/domains").json()["current"] == "cnc"
    back = client.post("/domain", json={"domain": "cnc"}, headers=headers)
    assert back.json()["status"]["domain"] == "cnc"
    assert set(client.get("/config", headers=headers).json()["levers"]) == set(LEVER_NAMES)
