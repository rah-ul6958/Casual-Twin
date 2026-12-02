"""A simulated cloud service with a KNOWN causal structure: the second domain (Phase 7, task C5).

The chain is the one an on-call engineer reasons about:

    request_rate -> cpu_util -> queue_depth -> latency_ms -> error_rate -> outage (failure)

with two control levers, cache_hit_rate (served from cache, so less CPU) and replica_count
(capacity, acting after 2 steps while new replicas warm up), and a symptom: log_volume rises with
traffic and with errors, so it is correlated with outages, but nothing depends on it. Lowering the
log level never prevents an outage. All constants are illustrative.

The simulator has the same public interface as the spindle's MachineSimulator (intervene, fork,
faults, sensor / event / ground-truth tables), so the engine, optimizer, benchmark helpers and the
live loop can use either. The outcome column keeps the engine's name "failure"; here it means an
outage. During the restart after an outage the service is down (machine_running = 0) and the
restart is logged as a "maintenance" event, so those rows are regime breaks, as on the spindle.
"""

import copy
import json
import math
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from causaltwin.config import (
    CLOUD_CACHE_DEGRADATION_FINAL_MAX_HIT,
    CLOUD_CACHE_LOSS_PROGRESS,
    CLOUD_DEFAULT_CONFIG,
    CLOUD_DEFAULT_N_STEPS,
    CLOUD_FAULT_NAMES,
    CLOUD_INTERNAL_SENSOR_NAMES,
    CLOUD_LEVER_NAMES,
    CLOUD_MEASURED_VARIABLES,
    CLOUD_NORMAL_COMFORT_RANGES,
    CLOUD_PHYSICAL_BOUNDS,
    CLOUD_SCENARIO_SEEDS,
    CLOUD_SPIKE_END,
    CLOUD_SPIKE_EXTRA_REQUESTS,
    CLOUD_SPIKE_PEAK,
    CLOUD_SPIKE_START,
    CLOUD_UNDER_PROVISIONED_FINAL_EXTRA_REQUESTS,
    CLOUD_UNDER_PROVISIONED_FINAL_MAX_REPLICAS,
    SECONDS_PER_STEP,
    SIMULATION_START_TIME,
    STEPS_PER_DAY,
    CloudSimulatorConfig,
)
from causaltwin.simulator.machine import sigmoid
from causaltwin.simulator.operator import OperatingProfile, OperatorModel
from causaltwin.simulator.random_stream import RandomStream
from causaltwin.utils.activity_log import get_activity_logger
from causaltwin.utils.timing import timed_step


def compute_outage_hazard(error_rate: float, config: CloudSimulatorConfig) -> float:
    """Per-step outage probability. Depends ONLY on the error rate (log volume is not an argument)."""
    return sigmoid(config.hazard_error_coef * (error_rate - config.hazard_error_threshold) + config.hazard_intercept)


def _clip(variable: str, value: float) -> float:
    """Keep a value inside its sensible bounds."""
    low, high = CLOUD_PHYSICAL_BOUNDS[variable]
    return min(high, max(low, value))


# ---------------------------------------------------------------------------
# Operating profiles (how lever ranges and traffic change over a run)
# ---------------------------------------------------------------------------
class CloudProfile(OperatingProfile):
    """Base cloud profile: the configured lever ranges and no extra traffic."""

    def request_offset(self, step: int) -> float:
        """Extra requests per second (0 in normal operation)."""
        return 0.0


class CloudNormalProfile(CloudProfile):
    """Stable operation: the cache is warm and capacity is comfortable."""

    def lever_range(self, lever: str, step: int) -> tuple[float, float]:
        """Intersect the allowed range with the comfortable range."""
        low, high = super().lever_range(lever, step)
        comfort_low, comfort_high = CLOUD_NORMAL_COMFORT_RANGES[lever]
        return max(low, comfort_low), min(high, comfort_high)


class TrafficSpikeProfile(CloudProfile):
    """Traffic rises sharply (a launch or a marketing campaign), holds, then recovers."""

    def request_offset(self, step: int) -> float:
        """Piecewise-linear traffic bump in requests per second."""
        progress = self.progress(step)
        if progress < CLOUD_SPIKE_START or progress > CLOUD_SPIKE_END:
            return 0.0
        if progress < CLOUD_SPIKE_PEAK:
            return CLOUD_SPIKE_EXTRA_REQUESTS * (progress - CLOUD_SPIKE_START) / (CLOUD_SPIKE_PEAK - CLOUD_SPIKE_START)
        return CLOUD_SPIKE_EXTRA_REQUESTS * (CLOUD_SPIKE_END - progress) / (CLOUD_SPIKE_END - CLOUD_SPIKE_PEAK)


class UnderProvisionedProfile(CloudProfile):
    """Traffic keeps growing while available capacity shrinks (a budget cut or lost hosts)."""

    def lever_range(self, lever: str, step: int) -> tuple[float, float]:
        """Lower the ceiling on replicas as the run progresses."""
        low, high = super().lever_range(lever, step)
        if lever == "replica_count":
            high = high - self.progress(step) * (high - CLOUD_UNDER_PROVISIONED_FINAL_MAX_REPLICAS)
        return low, high

    def request_offset(self, step: int) -> float:
        """Organic traffic growth, linear over the run."""
        return CLOUD_UNDER_PROVISIONED_FINAL_EXTRA_REQUESTS * self.progress(step)


class CacheDegradationProfile(CloudProfile):
    """The cache gets less effective over the run; cache nodes are lost halfway through."""

    def lever_range(self, lever: str, step: int) -> tuple[float, float]:
        """Lower the ceiling on the cache hit rate as the run progresses."""
        low, high = super().lever_range(lever, step)
        if lever == "cache_hit_rate":
            high = high - self.progress(step) * (high - CLOUD_CACHE_DEGRADATION_FINAL_MAX_HIT)
        return low, high


# ---------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------
class CloudSimulator:
    """Step-by-step simulator of the service, with interventions and fault injection."""

    measured_variables: tuple[str, ...] = CLOUD_MEASURED_VARIABLES

    def __init__(
        self,
        config: CloudSimulatorConfig | None = None,
        seed: int = CLOUD_SCENARIO_SEEDS["normal"],
        profile: CloudProfile | None = None,
    ) -> None:
        """Create a simulator at a steady initial state."""
        self.config = config or CLOUD_DEFAULT_CONFIG
        self.seed = seed
        self.profile = profile or CloudProfile(self.config, total_steps=CLOUD_DEFAULT_N_STEPS)
        self.random_stream = RandomStream(seed)
        self.operator = OperatorModel(self.config, self.profile, CLOUD_LEVER_NAMES)
        self.current_step = 0

        self.active_faults: set[str] = set()
        self.interventions: dict[str, float] = {}
        self._scheduled_actions: list[tuple[int, str, str, float | None]] = []
        self._downtime_remaining = 0
        self._request_drift = 0.0
        self._current_hazard = 0.0

        initial_state = self._initial_true_state()
        # Two previous true states are kept because replica_count acts with lag 2.
        self._previous_states: list[dict[str, float]] = [dict(initial_state), dict(initial_state)]
        self._latest_measured: dict[str, float] = dict(initial_state)
        self._sensor_records: dict[str, list[float]] = {
            name: [] for name in ("step", *CLOUD_MEASURED_VARIABLES, "failure", "machine_running")
        }
        self._truth_records: dict[str, list[float]] = {
            name: [] for name in ("step", *(f"true_{v}" for v in CLOUD_INTERNAL_SENSOR_NAMES), "true_hazard")
        }
        self._truth_fault_records: list[str] = []
        self._events: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # Public API (the same as MachineSimulator's)
    # ------------------------------------------------------------------
    def intervene(self, variable: str, value: float, start_step: int | None = None) -> None:
        """Apply do(variable = value) from `start_step` (default: the next step) onward."""
        if variable not in CLOUD_MEASURED_VARIABLES:
            raise ValueError(f"Cannot intervene on unknown variable '{variable}'")
        low, high = CLOUD_PHYSICAL_BOUNDS[variable]
        if not low <= value <= high:
            raise ValueError(f"do({variable}={value}) is outside the bounds [{low}, {high}]")
        if start_step is None or start_step <= self.current_step:
            self.interventions[variable] = float(value)
        else:
            self._scheduled_actions.append((start_step, "intervene", variable, float(value)))

    def release(self, variable: str) -> None:
        """Remove an intervention (active or scheduled) so the variable follows its normal dynamics."""
        self.interventions.pop(variable, None)
        self._scheduled_actions = [
            action for action in self._scheduled_actions if not (action[1] == "intervene" and action[2] == variable)
        ]

    def set_profile(self, profile: CloudProfile, config: CloudSimulatorConfig | None = None) -> None:
        """Switch the operating profile (and optionally the config) mid-run; the state carries over."""
        if config is not None:
            self.config = config
            self.operator.config = config
        self.profile = profile
        self.operator.profile = profile

    def fork(
        self,
        seed: int | None = None,
        config_overrides: dict[str, Any] | None = None,
        keep_history: bool = False,
    ) -> "CloudSimulator":
        """Return an independent copy that continues from the current state (see MachineSimulator.fork)."""
        clone = copy.copy(self)
        clone.config = replace(self.config, **config_overrides) if config_overrides else self.config
        clone.profile = copy.copy(self.profile)
        clone.profile.config = clone.config
        clone.operator = copy.copy(self.operator)
        clone.operator.config = clone.config
        clone.operator.profile = clone.profile
        clone.operator.setpoints = dict(self.operator.setpoints)
        clone.operator.adjustments = dict(self.operator.adjustments)
        clone.random_stream = RandomStream(seed) if seed is not None else copy.deepcopy(self.random_stream)
        clone.active_faults = set(self.active_faults)
        clone.interventions = dict(self.interventions)
        clone._scheduled_actions = list(self._scheduled_actions)
        clone._previous_states = [dict(state) for state in self._previous_states]
        clone._latest_measured = dict(self._latest_measured)
        if keep_history:
            clone._sensor_records = {name: list(values) for name, values in self._sensor_records.items()}
            clone._truth_records = {name: list(values) for name, values in self._truth_records.items()}
            clone._truth_fault_records = list(self._truth_fault_records)
            clone._events = list(self._events)
        else:
            clone._sensor_records = {name: [] for name in self._sensor_records}
            clone._truth_records = {name: [] for name in self._truth_records}
            clone._truth_fault_records = []
            clone._events = []
        return clone

    def inject_fault(self, name: str, start_step: int | None = None) -> None:
        """Inject a structural fault now, or schedule it for `start_step`."""
        self._validate_fault(name)
        if start_step is None or start_step <= self.current_step:
            if name not in self.active_faults:
                self.active_faults.add(name)
                self._log_event("fault_injected", {"fault": name})
        else:
            self._scheduled_actions.append((start_step, "inject", name, None))

    def clear_fault(self, name: str, start_step: int | None = None) -> None:
        """Clear a structural fault now, or schedule the clearing for `start_step`."""
        self._validate_fault(name)
        if start_step is None or start_step <= self.current_step:
            if name in self.active_faults:
                self.active_faults.discard(name)
                self._log_event("fault_cleared", {"fault": name})
        else:
            self._scheduled_actions.append((start_step, "clear", name, None))

    def replace_tool(self) -> None:
        """The service has no tool to replace; the optimizer never proposes this action here."""
        raise ValueError("The cloud service has no maintenance action like a tool change.")

    def get_true_hazard(self) -> float:
        """Return the true outage probability of the latest step (VALIDATION ONLY)."""
        return self._current_hazard

    def get_state(self) -> dict[str, object]:
        """Return a snapshot of the latest measured values and simulator status."""
        return {
            "step": self.current_step,
            "measured": dict(self._latest_measured),
            "machine_running": self._downtime_remaining == 0,
            "active_faults": sorted(self.active_faults),
            "interventions": dict(self.interventions),
        }

    def run(self, n_steps: int) -> None:
        """Advance the simulator by `n_steps` steps."""
        for _ in range(n_steps):
            self.step()

    def step(self) -> dict[str, float]:
        """Advance the service by one step (10 seconds) and return the measured values."""
        step_index = self.current_step
        config = self.config
        random_stream = self.random_stream
        self._apply_scheduled_actions(step_index)

        previous = self._previous_states[-1]  # values at t-1
        before_previous = self._previous_states[-2]  # values at t-2
        service_up = self._downtime_remaining == 0

        # --- traffic (environment) ---
        self._request_drift = (
            config.request_drift_persistence * self._request_drift + config.request_drift_std * random_stream.normal()
        )
        daily_cycle = config.request_daily_amplitude * math.sin(2.0 * math.pi * step_index / STEPS_PER_DAY)
        request_rate = (
            config.request_base
            + daily_cycle
            + self._request_drift
            + self.profile.request_offset(step_index)
            + config.request_burst_std * random_stream.normal()
        )

        # --- control levers (operator, then interventions) ---
        lever_values, setpoint_changes = self.operator.update(step_index, random_stream)
        for lever, old_value, new_value in setpoint_changes:
            self._log_event("setpoint_change", {"lever": lever, "old": round(old_value, 3), "new": round(new_value, 3)})
        true_state: dict[str, float] = {"request_rate": request_rate, **lever_values}
        for variable in ("request_rate", *CLOUD_LEVER_NAMES):
            if variable in self.interventions:
                true_state[variable] = self.interventions[variable]
            true_state[variable] = _clip(variable, true_state[variable])

        # --- internal dynamics (all effects lagged by 1 or 2 steps) ---
        cache_effect = config.cpu_per_cache
        if "cache_node_loss" in self.active_faults:
            cache_effect *= config.cache_loss_effect_factor
        per_request = config.cpu_per_request
        if "noisy_neighbor" in self.active_faults:
            per_request *= config.noisy_neighbor_cpu_factor
        cpu_target = (
            config.cpu_base
            + per_request * previous["request_rate"]
            - cache_effect * previous["cache_hit_rate"]
            - config.cpu_per_replica * before_previous["replica_count"]
        )
        true_state["cpu_util"] = self._first_order(
            previous["cpu_util"], cpu_target, config.cpu_inertia, config.cpu_process_noise
        )
        queue_target = config.queue_base + config.queue_per_cpu * previous["cpu_util"]
        true_state["queue_depth"] = self._first_order(
            previous["queue_depth"], queue_target, config.queue_inertia, config.queue_process_noise
        )
        latency_target = config.latency_base + config.latency_per_queue * previous["queue_depth"]
        true_state["latency_ms"] = self._first_order(
            previous["latency_ms"], latency_target, config.latency_inertia, config.latency_process_noise
        )
        error_target = config.error_base + config.error_per_latency * previous["latency_ms"]
        true_state["error_rate"] = self._first_order(
            previous["error_rate"], error_target, config.error_inertia, config.error_process_noise
        )
        log_target = (
            config.log_base
            + config.log_per_request * previous["request_rate"]
            + config.log_per_error * previous["error_rate"]
        )
        true_state["log_volume"] = self._first_order(
            previous["log_volume"], log_target, config.log_inertia, config.log_process_noise
        )
        for variable in CLOUD_INTERNAL_SENSOR_NAMES:
            if variable in self.interventions:
                true_state[variable] = self.interventions[variable]
            true_state[variable] = _clip(variable, true_state[variable])

        # --- outage (hazard uses the error rate at t-1) ---
        self._current_hazard = compute_outage_hazard(previous["error_rate"], config) if service_up else 0.0
        outage_draw = random_stream.uniform()
        outage = config.failures_enabled and service_up and outage_draw < self._current_hazard

        # --- measurement (small reading noise; levers are logged settings, recorded exactly) ---
        measured = dict(true_state)
        measured["request_rate"] = _clip(
            "request_rate", true_state["request_rate"] + config.request_sensor_noise * random_stream.normal()
        )
        sensor_noise_levels = {
            "cpu_util": config.cpu_sensor_noise,
            "queue_depth": config.queue_sensor_noise,
            "latency_ms": config.latency_sensor_noise,
            "error_rate": config.error_sensor_noise,
            "log_volume": config.log_sensor_noise,
        }
        for variable, noise_level in sensor_noise_levels.items():
            measured[variable] = _clip(variable, true_state[variable] + noise_level * random_stream.normal())

        # --- outage and restart ---
        if outage:
            self._log_event("failure", {"error_rate": round(measured["error_rate"], 3), "kind": "outage"})
            self._downtime_remaining = config.outage_downtime_steps
        elif not service_up:
            self._downtime_remaining -= 1
            if self._downtime_remaining == 0:
                # The restart drains the queue: a regime break (logged as maintenance), not dynamics.
                true_state["queue_depth"] = 0.0
                measured["queue_depth"] = 0.0
                self._log_event("maintenance", {"action": "service restarted after the outage"})

        self._record(step_index, true_state, measured, outage, service_up)
        self._previous_states = [previous, true_state]
        self._latest_measured = measured
        self.current_step += 1
        return measured

    # ------------------------------------------------------------------
    # Output tables
    # ------------------------------------------------------------------
    def get_sensor_dataframe(self) -> pd.DataFrame:
        """Return all measured values recorded so far, one row per step."""
        sensor_dataframe = pd.DataFrame(self._sensor_records)
        sensor_dataframe["step"] = sensor_dataframe["step"].astype(int)
        sensor_dataframe["failure"] = sensor_dataframe["failure"].astype(int)
        sensor_dataframe["machine_running"] = sensor_dataframe["machine_running"].astype(int)
        sensor_dataframe.insert(0, "timestamp", _steps_to_timestamps(sensor_dataframe["step"]))
        return sensor_dataframe

    def get_event_dataframe(self) -> pd.DataFrame:
        """Return the event log (timestamp, step, event_type, details as JSON text)."""
        event_dataframe = pd.DataFrame(self._events, columns=["step", "event_type", "details"])
        event_dataframe["step"] = event_dataframe["step"].astype(int)
        event_dataframe.insert(0, "timestamp", _steps_to_timestamps(event_dataframe["step"]))
        return event_dataframe

    def get_ground_truth_dataframe(self) -> pd.DataFrame:
        """Return simulator ground truth (true states, true hazard, faults). VALIDATION ONLY."""
        truth_dataframe = pd.DataFrame(self._truth_records)
        truth_dataframe["step"] = truth_dataframe["step"].astype(int)
        truth_dataframe["active_faults"] = self._truth_fault_records
        return truth_dataframe

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _first_order(self, previous_value: float, target: float, inertia: float, noise_std: float) -> float:
        """First-order lag: move part of the way toward the target."""
        return inertia * previous_value + (1.0 - inertia) * target + noise_std * self.random_stream.normal()

    def _initial_true_state(self) -> dict[str, float]:
        """Approximate steady state with every lever at mid-range."""
        config = self.config
        state = {lever: self.operator.setpoints[lever] for lever in CLOUD_LEVER_NAMES}
        state["request_rate"] = config.request_base
        state["cpu_util"] = (
            config.cpu_base
            + config.cpu_per_request * state["request_rate"]
            - config.cpu_per_cache * state["cache_hit_rate"]
            - config.cpu_per_replica * state["replica_count"]
        )
        state["queue_depth"] = config.queue_base + config.queue_per_cpu * state["cpu_util"]
        state["latency_ms"] = config.latency_base + config.latency_per_queue * state["queue_depth"]
        state["error_rate"] = config.error_base + config.error_per_latency * state["latency_ms"]
        state["log_volume"] = (
            config.log_base
            + config.log_per_request * state["request_rate"]
            + config.log_per_error * state["error_rate"]
        )
        return {name: _clip(name, value) for name, value in state.items()}

    def _apply_scheduled_actions(self, step_index: int) -> None:
        """Run any fault injections, fault clearings or interventions due at this step."""
        due_actions = [action for action in self._scheduled_actions if action[0] <= step_index]
        if not due_actions:
            return
        self._scheduled_actions = [action for action in self._scheduled_actions if action[0] > step_index]
        for _, kind, name, value in sorted(due_actions, key=lambda action: action[0]):
            if kind == "inject":
                self.inject_fault(name)
            elif kind == "clear":
                self.clear_fault(name)
            elif kind == "intervene" and value is not None:
                self.interventions[name] = value

    def _validate_fault(self, name: str) -> None:
        """Raise a clear error for an unknown fault name."""
        if name not in CLOUD_FAULT_NAMES:
            raise ValueError(f"Unknown fault '{name}'. Known faults: {', '.join(CLOUD_FAULT_NAMES)}")

    def _log_event(self, event_type: str, details: dict[str, object]) -> None:
        """Append one entry to the event log at the current step."""
        self._events.append({"step": self.current_step, "event_type": event_type, "details": json.dumps(details)})

    def _record(
        self,
        step_index: int,
        true_state: dict[str, float],
        measured: dict[str, float],
        outage: bool,
        service_up: bool,
    ) -> None:
        """Store one row of measured data and one row of ground truth."""
        records = self._sensor_records
        records["step"].append(step_index)
        for variable in CLOUD_MEASURED_VARIABLES:
            records[variable].append(measured[variable])
        records["failure"].append(1 if outage else 0)
        records["machine_running"].append(1 if service_up else 0)

        truth = self._truth_records
        truth["step"].append(step_index)
        for variable in CLOUD_INTERNAL_SENSOR_NAMES:
            truth[f"true_{variable}"].append(true_state[variable])
        truth["true_hazard"].append(self._current_hazard)
        self._truth_fault_records.append(",".join(sorted(self.active_faults)))


def _steps_to_timestamps(steps: pd.Series) -> pd.Series:
    """Convert step numbers into wall-clock timestamps (simulated clock)."""
    start_time = pd.Timestamp(SIMULATION_START_TIME)
    return start_time + pd.to_timedelta(steps.to_numpy() * SECONDS_PER_STEP, unit="s")


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CloudScenario:
    """Static description of one cloud scenario."""

    name: str
    description: str
    profile_class: type[CloudProfile]
    faults: tuple[tuple[float, str, str], ...] = ()  # (progress 0..1, "inject"/"clear", fault name)


CLOUD_SCENARIOS: dict[str, CloudScenario] = {
    "normal": CloudScenario("normal", "Steady traffic, warm cache, comfortable capacity.", CloudNormalProfile),
    "traffic_spike": CloudScenario(
        "traffic_spike", "Traffic rises sharply, holds, then recovers.", TrafficSpikeProfile
    ),
    "under_provisioned": CloudScenario(
        "under_provisioned", "Traffic grows while available replicas shrink.", UnderProvisionedProfile
    ),
    "cache_degradation": CloudScenario(
        "cache_degradation",
        "The cache gets less effective, then cache nodes are lost mid-run.",
        CacheDegradationProfile,
        faults=((CLOUD_CACHE_LOSS_PROGRESS, "inject", "cache_node_loss"),),
    ),
}


@dataclass
class CloudSimulationResult:
    """Everything a cloud simulation run produces. `ground_truth` is for validation only."""

    sensors: pd.DataFrame
    events: pd.DataFrame
    ground_truth: pd.DataFrame
    simulator: CloudSimulator


def _scenario(name: str) -> CloudScenario:
    """Look up a scenario, with a clear error for unknown names."""
    if name not in CLOUD_SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Known: {', '.join(CLOUD_SCENARIOS)}")
    return CLOUD_SCENARIOS[name]


def _schedule_faults(simulator: CloudSimulator, scenario: CloudScenario, start_step: int, n_steps: int) -> None:
    """Schedule a scenario's faults relative to the step where the scenario starts."""
    for progress, action, fault_name in scenario.faults:
        fault_step = start_step + int(progress * n_steps)
        if action == "inject":
            simulator.inject_fault(fault_name, start_step=fault_step)
        else:
            simulator.clear_fault(fault_name, start_step=fault_step)


def build_cloud_simulator(
    scenario_name: str, n_steps: int = CLOUD_DEFAULT_N_STEPS, seed: int | None = None
) -> CloudSimulator:
    """Create a simulator configured for a scenario (faults scheduled, not yet run)."""
    scenario = _scenario(scenario_name)
    profile = scenario.profile_class(CLOUD_DEFAULT_CONFIG, total_steps=n_steps)
    simulator = CloudSimulator(
        CLOUD_DEFAULT_CONFIG, seed=CLOUD_SCENARIO_SEEDS[scenario_name] if seed is None else seed, profile=profile
    )
    _schedule_faults(simulator, scenario, 0, n_steps)
    return simulator


def switch_cloud_scenario(simulator: CloudSimulator, scenario_name: str, n_steps: int = CLOUD_DEFAULT_N_STEPS) -> None:
    """Switch a running simulator to another scenario without restarting the service."""
    scenario = _scenario(scenario_name)
    profile = scenario.profile_class(simulator.config, total_steps=n_steps, start_step=simulator.current_step)
    simulator.set_profile(profile)
    _schedule_faults(simulator, scenario, simulator.current_step, n_steps)
    get_activity_logger().log(
        "switch_scenario", f"Switched to cloud scenario '{scenario_name}'", details={"step": simulator.current_step}
    )


def run_cloud_scenario_cycle(
    cycle: tuple[str, ...], chunk_steps: int, n_steps: int, seed: int
) -> CloudSimulationResult:
    """One continuous run that cycles through several scenarios (no artificial joins)."""
    with timed_step("simulate", f"Simulated cloud scenario cycle {', '.join(cycle)}") as timer:
        simulator = CloudSimulator(CLOUD_DEFAULT_CONFIG, seed=seed)
        for _ in range(n_steps):
            if simulator.current_step % chunk_steps == 0:
                name = cycle[(simulator.current_step // chunk_steps) % len(cycle)]
                switch_cloud_scenario(simulator, name, n_steps=chunk_steps)
            simulator.step()
        sensors = simulator.get_sensor_dataframe()
        timer.details.update({"n_steps": n_steps, "outages": int(sensors["failure"].sum())})
    return CloudSimulationResult(
        sensors, simulator.get_event_dataframe(), simulator.get_ground_truth_dataframe(), simulator
    )


def run_cloud_scenario(
    scenario_name: str, n_steps: int = CLOUD_DEFAULT_N_STEPS, seed: int | None = None
) -> CloudSimulationResult:
    """Run one cloud scenario and return sensors, events and ground truth."""
    simulator = build_cloud_simulator(scenario_name, n_steps, seed)
    simulator.run(n_steps)
    return CloudSimulationResult(
        simulator.get_sensor_dataframe(),
        simulator.get_event_dataframe(),
        simulator.get_ground_truth_dataframe(),
        simulator,
    )


# ---------------------------------------------------------------------------
# The true graph (ground truth, mirrors the equations in CloudSimulator.step exactly)
# ---------------------------------------------------------------------------
CLOUD_TRUE_EDGES: list[dict[str, object]] = [
    {
        "cause": "request_rate",
        "effect": "cpu_util",
        "lag": 1,
        "sign": "+",
        "edge_type": "cross",
        "explanation": "More requests per second need more CPU.",
    },
    {
        "cause": "cache_hit_rate",
        "effect": "cpu_util",
        "lag": 1,
        "sign": "-",
        "edge_type": "cross",
        "explanation": "Requests served from the cache skip the backend's CPU work.",
    },
    {
        "cause": "replica_count",
        "effect": "cpu_util",
        "lag": 2,
        "sign": "-",
        "edge_type": "cross",
        "explanation": "More replicas share the work; new replicas need about 20 s to warm up.",
    },
    {
        "cause": "cpu_util",
        "effect": "queue_depth",
        "lag": 1,
        "sign": "+",
        "edge_type": "cross",
        "explanation": "Busy CPUs take requests off the queue more slowly, so it grows.",
    },
    {
        "cause": "queue_depth",
        "effect": "latency_ms",
        "lag": 1,
        "sign": "+",
        "edge_type": "cross",
        "explanation": "Time spent waiting in the queue adds to the response time.",
    },
    {
        "cause": "latency_ms",
        "effect": "error_rate",
        "lag": 1,
        "sign": "+",
        "edge_type": "cross",
        "explanation": "Slow responses hit client and gateway timeouts, which count as errors.",
    },
    {
        "cause": "error_rate",
        "effect": "failure",
        "lag": 1,
        "sign": "+",
        "edge_type": "cross",
        "explanation": "A high error rate trips health checks and cascades into an outage.",
    },
    {
        "cause": "request_rate",
        "effect": "log_volume",
        "lag": 1,
        "sign": "+",
        "edge_type": "cross",
        "explanation": "Every request writes access log lines.",
    },
    {
        "cause": "error_rate",
        "effect": "log_volume",
        "lag": 1,
        "sign": "+",
        "edge_type": "cross",
        "explanation": "Errors write stack traces, so log volume rises with errors.",
    },
    {
        "cause": "request_rate",
        "effect": "request_rate",
        "lag": 1,
        "sign": "+",
        "edge_type": "self",
        "explanation": "Traffic drifts slowly (daily cycle plus a slow random walk).",
    },
    {
        "cause": "cpu_util",
        "effect": "cpu_util",
        "lag": 1,
        "sign": "+",
        "edge_type": "self",
        "explanation": "CPU utilisation is averaged over the scrape interval, so it carries over.",
    },
    {
        "cause": "queue_depth",
        "effect": "queue_depth",
        "lag": 1,
        "sign": "+",
        "edge_type": "self",
        "explanation": "Waiting requests stay in the queue until served.",
    },
    {
        "cause": "latency_ms",
        "effect": "latency_ms",
        "lag": 1,
        "sign": "+",
        "edge_type": "self",
        "explanation": "p95 latency is computed over a sliding window.",
    },
    {
        "cause": "error_rate",
        "effect": "error_rate",
        "lag": 1,
        "sign": "+",
        "edge_type": "self",
        "explanation": "The error rate is computed over a sliding window.",
    },
    {
        "cause": "log_volume",
        "effect": "log_volume",
        "lag": 1,
        "sign": "+",
        "edge_type": "self",
        "explanation": "Log shipping buffers lines, so the rate carries over.",
    },
]

CLOUD_GRAPH_NOTES: list[str] = [
    "log_volume has NO causal effect on outages (the cloud version of the Correlation Trap): it is driven by "
    "traffic and errors, the same conditions that lead to an outage.",
    "Control levers are also autocorrelated through setpoint persistence; this is operator behavior, not "
    "physics, so lever self-lags are not listed as edges.",
    "Faults change edge strengths: cache_node_loss weakens cache_hit_rate -> cpu_util to about 20%, "
    "noisy_neighbor strengthens request_rate -> cpu_util by half.",
    "Rows during the restart after an outage (machine_running == 0) and the restart row itself (a "
    "maintenance event, the queue is drained) are regime breaks, not causal dynamics.",
    "All coefficients are illustrative, not from a real service.",
]


def get_cloud_true_graph() -> dict[str, object]:
    """Return the cloud service's true graph as a JSON-ready dictionary."""
    return {"source": "Cloud simulator ground truth", "edges": CLOUD_TRUE_EDGES, "notes": CLOUD_GRAPH_NOTES}
