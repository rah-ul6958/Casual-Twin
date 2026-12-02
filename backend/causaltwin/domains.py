"""The simulated domains the same engine, optimizer and UI run on (Phase 7, task C5).

A domain bundles what differs between the CNC spindle and the cloud service: the variables and
their units, the control levers with their allowed ranges and illustrative costs, an optional
maintenance action (the spindle's tool change), the faults and scenarios, the symptom that
correlates with failure without causing it, the true graph, and how to build a simulator. The causal
engine never reads any of this: it discovers the structure from data in both domains.

The outcome column is called "failure" in both domains; for the cloud service it means an outage.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from causaltwin.config import (
    CLOUD_DEFAULT_CONFIG,
    CLOUD_FAULT_NAMES,
    CLOUD_LEVER_COSTS,
    CLOUD_LEVER_NAMES,
    CLOUD_MEASURED_VARIABLES,
    CLOUD_VARIABLE_INFO,
    DEFAULT_CONFIG,
    DEFAULT_DOMAIN,
    FAULT_NAMES,
    LEVER_COSTS,
    LEVER_NAMES,
    MEASURED_VARIABLES,
    TOOL_CHANGE_COST,
    TOOL_CHANGE_SIDE_EFFECT,
    VARIABLE_INFO,
)
from causaltwin.simulator.cloud import (
    CLOUD_SCENARIOS,
    CloudSimulator,
    build_cloud_simulator,
    get_cloud_true_graph,
    switch_cloud_scenario,
)
from causaltwin.simulator.machine import MachineSimulator
from causaltwin.simulator.scenarios import SCENARIOS, build_simulator, switch_scenario
from causaltwin.simulator.true_graph import get_true_graph

Simulator = MachineSimulator | CloudSimulator


@dataclass(frozen=True)
class LeverSpec:
    """One control lever: its allowed range and the illustrative cost of moving it."""

    name: str
    minimum: float
    maximum: float
    unit: str
    max_change_pct: float  # largest change allowed in one action, percent of the current value
    cost_per_pct: float  # cost units per percent of change
    side_effect_increase: str
    side_effect_decrease: str


@dataclass(frozen=True)
class MaintenanceAction:
    """A maintenance action the optimizer may consider: resetting one accumulating state to zero."""

    label: str  # "tool change"
    state_variable: str  # "tool_wear"
    cost: float
    side_effect: str


@dataclass(frozen=True)
class DomainSpec:
    """Everything that differs between the simulated domains."""

    name: str
    label: str
    description: str
    source_description: str  # what the live data is, as shown in the UI
    subject: str  # what an incident report is about (its SIMULATED DATA label)
    outcome_label: str  # what a "failure" is in this domain
    measured_variables: tuple[str, ...]
    variable_info: dict[str, dict[str, object]]
    levers: dict[str, LeverSpec]
    maintenance: MaintenanceAction | None
    faults: tuple[str, ...]
    scenarios: dict[str, str]  # name -> description
    symptom: str  # the variable that correlates with failure but causes nothing
    demo_available: bool  # the guided demo script is written for the spindle
    build: Callable[[str, int, int | None], Simulator]
    switch: Callable[[Any, str, int], None]
    graph: Callable[[], dict[str, object]]

    @property
    def lever_names(self) -> tuple[str, ...]:
        """The control levers, in a fixed order."""
        return tuple(self.levers)

    def build_simulator(self, scenario: str, n_steps: int, seed: int | None = None) -> Simulator:
        """A simulator for one of this domain's scenarios."""
        return self.build(scenario, n_steps, seed)

    def switch_scenario(self, simulator: Simulator, scenario: str, n_steps: int) -> None:
        """Switch a running simulator of this domain to another scenario."""
        self.switch(simulator, scenario, n_steps)

    def true_graph(self) -> dict[str, object]:
        """The simulator's true causal graph (validation only)."""
        return self.graph()

    def roles(self) -> dict[str, str]:
        """Column roles for the engine (control, environment, sensor, outcome)."""
        return {name: str(info["type"]) for name, info in self.variable_info.items()}


def _lever_specs(
    names: tuple[str, ...], settings: dict[str, Any], costs: dict[str, Any], info: dict[str, dict[str, object]]
) -> dict[str, LeverSpec]:
    """Combine the operator ranges, cost model and units of each lever."""
    return {
        name: LeverSpec(
            name=name,
            minimum=settings[name].minimum,
            maximum=settings[name].maximum,
            unit=str(info[name]["unit"]),
            max_change_pct=costs[name].max_change_pct,
            cost_per_pct=costs[name].cost_per_pct,
            side_effect_increase=costs[name].side_effect_increase,
            side_effect_decrease=costs[name].side_effect_decrease,
        )
        for name in names
    }


def _build_cnc(scenario: str, n_steps: int, seed: int | None) -> Simulator:
    """The spindle simulator for a scenario."""
    return build_simulator(scenario, n_steps=n_steps, seed=seed)


def _build_cloud(scenario: str, n_steps: int, seed: int | None) -> Simulator:
    """The cloud simulator for a scenario."""
    return build_cloud_simulator(scenario, n_steps=n_steps, seed=seed)


def _switch_cnc(simulator: Any, scenario: str, n_steps: int) -> None:
    """Switch a running spindle simulator to another scenario."""
    switch_scenario(simulator, scenario, n_steps=n_steps)


def _switch_cloud(simulator: Any, scenario: str, n_steps: int) -> None:
    """Switch a running cloud simulator to another scenario."""
    switch_cloud_scenario(simulator, scenario, n_steps=n_steps)


CNC_DOMAIN = DomainSpec(
    name="cnc",
    label="CNC spindle",
    description="A simulated CNC milling spindle: bearing temperature and tool wear cause failures; "
    "vibration only correlates with them.",
    source_description="Simulated CNC spindle (illustrative constants)",
    subject="simulated CNC spindle, not a real machine",
    outcome_label="spindle failure",
    measured_variables=MEASURED_VARIABLES,
    variable_info=VARIABLE_INFO,
    levers=_lever_specs(LEVER_NAMES, DEFAULT_CONFIG.levers, LEVER_COSTS, VARIABLE_INFO),
    maintenance=MaintenanceAction("tool change", "tool_wear", TOOL_CHANGE_COST, TOOL_CHANGE_SIDE_EFFECT),
    faults=FAULT_NAMES,
    scenarios={name: definition.description for name, definition in SCENARIOS.items()},
    symptom="vibration",
    demo_available=True,
    build=_build_cnc,
    switch=_switch_cnc,
    graph=get_true_graph,
)

CLOUD_DOMAIN = DomainSpec(
    name="cloud",
    label="Cloud service",
    description="A simulated web service: traffic drives CPU, queueing, latency and errors, which cause outages; "
    "log volume only correlates with them.",
    source_description="Simulated cloud service (illustrative constants)",
    subject="simulated cloud service, not a real service",
    outcome_label="outage",
    measured_variables=CLOUD_MEASURED_VARIABLES,
    variable_info=CLOUD_VARIABLE_INFO,
    levers=_lever_specs(CLOUD_LEVER_NAMES, CLOUD_DEFAULT_CONFIG.levers, CLOUD_LEVER_COSTS, CLOUD_VARIABLE_INFO),
    maintenance=None,
    faults=CLOUD_FAULT_NAMES,
    scenarios={name: scenario.description for name, scenario in CLOUD_SCENARIOS.items()},
    symptom="log_volume",
    demo_available=False,
    build=_build_cloud,
    switch=_switch_cloud,
    graph=get_cloud_true_graph,
)

DOMAINS: dict[str, DomainSpec] = {CNC_DOMAIN.name: CNC_DOMAIN, CLOUD_DOMAIN.name: CLOUD_DOMAIN}


def get_domain(name: str | None = None) -> DomainSpec:
    """A domain by name (the spindle by default), with a clear error for unknown names."""
    key = name or DEFAULT_DOMAIN
    if key not in DOMAINS:
        raise ValueError(f"Unknown domain '{key}'. Known: {', '.join(DOMAINS)}")
    return DOMAINS[key]
