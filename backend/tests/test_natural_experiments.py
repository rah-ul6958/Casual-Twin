"""Natural experiments (Phase 7, task C1): setpoint changes as interventions, checked against the graph."""

import warnings
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from causaltwin.config import (
    LEVER_NAMES,
    NATURAL_EXPERIMENT_POST_STEPS,
    NATURAL_EXPERIMENT_PRE_STEPS,
    VALIDATION_CHUNK_STEPS,
    VALIDATION_SCENARIO_CYCLE,
    VALIDATION_TRAINING_STEPS,
)
from causaltwin.engine.natural_experiments import (
    evidence_for_engine_data,
    find_setpoint_changes,
    measure_lever_effects,
)
from causaltwin.ingestion import align_events
from causaltwin.intelligence.training import TrainedModels, train_models
from causaltwin.simulator import get_true_graph
from causaltwin.simulator.scenarios import run_scenario_cycle

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def models() -> TrainedModels:
    """Trained engine and its training history (from the cache when up to date)."""
    return train_models()


def _synthetic(n_rows: int = 6000, seed: int = 0) -> pd.DataFrame:
    """A lever with occasional setpoint steps, a sensor it drives (+2 per unit, one step later), and one it does not."""
    rng = np.random.default_rng(seed)
    setpoint = np.zeros(n_rows)
    level = 10.0
    for row in range(n_rows):
        if row % 40 == 20:
            level = rng.uniform(5.0, 15.0)
        setpoint[row] = level
    lever = setpoint + rng.normal(0.0, 0.05, n_rows)
    driven = np.zeros(n_rows)
    for row in range(1, n_rows):
        driven[row] = 0.5 * driven[row - 1] + 1.0 * lever[row - 1] + rng.normal(0.0, 0.3)
    unrelated = np.cumsum(rng.normal(0.0, 0.1, n_rows)) + rng.normal(0.0, 0.3, n_rows)
    return pd.DataFrame({"lever": lever, "driven": driven, "unrelated": unrelated})


def test_event_study_recovers_a_known_effect_and_finds_none_where_there_is_none() -> None:
    """The pooled effect of the lever on the driven sensor is clearly positive; on the unrelated one it is not."""
    data = _synthetic()
    changes = find_setpoint_changes(data, ["lever"])
    assert len(changes.rows["lever"]) > 100
    effects = measure_lever_effects(data, ["lever"], ["driven", "unrelated"], changes)
    driven, unrelated = effects[("lever", "driven")], effects[("lever", "unrelated")]
    assert driven.effect is not None and driven.lower is not None and driven.lower > 0.5
    assert unrelated.lower is not None and unrelated.upper is not None
    assert unrelated.lower <= 0.0 <= unrelated.upper
    # Before the change the curve is flat (the pre-change trend is fitted there).
    assert all(abs(point.effect) < 0.2 for point in driven.curve if point.lag < 0)


def test_overlapping_changes_and_disruptions_are_excluded() -> None:
    """A second change or a maintenance event inside the window removes the event."""
    data = _synthetic()
    clean = find_setpoint_changes(data, ["lever"]).rows["lever"]
    first = clean[0]
    disrupted = data.copy()
    disrupted["event_maintenance"] = 0
    disrupted.loc[first + 2, "event_maintenance"] = 1
    assert first not in find_setpoint_changes(disrupted, ["lever"]).rows["lever"]
    overlapping = data.copy()
    overlapping.loc[first + 3 :, "lever"] += 8.0  # another jump three steps later
    assert first not in find_setpoint_changes(overlapping, ["lever"]).rows["lever"]
    assert NATURAL_EXPERIMENT_PRE_STEPS > 3 and NATURAL_EXPERIMENT_POST_STEPS > 3


def _true_relations() -> tuple[set[tuple[str, str]], dict[str, set[str]]]:
    """True direct edges and, per lever, every variable it reaches in the simulator's true graph."""
    true_graph_edges = cast(list[dict[str, Any]], get_true_graph()["edges"])
    edges = {(edge["cause"], edge["effect"]) for edge in true_graph_edges if edge["cause"] != edge["effect"]}
    reached: dict[str, set[str]] = {}
    for lever in LEVER_NAMES:
        found, frontier = {lever}, [lever]
        while frontier:
            current = frontier.pop()
            for cause, effect in edges:
                if cause == current and effect not in found:
                    found.add(effect)
                    frontier.append(effect)
        reached[lever] = found
    return edges, reached


@pytest.mark.parametrize("dataset", ["training", "independent"])
def test_simulated_lever_edges_are_verified_and_absent_links_show_nothing(models: TrainedModels, dataset: str) -> None:
    """Every true lever edge is verified by intervention; no pair without a true causal path shows an effect.

    Run on the training history and on an independent simulation (different seed) the method never saw.
    """
    engine = models.engine
    assert engine.window is not None and engine.model is not None
    if dataset == "training":
        data = models.training_data
    else:
        run = run_scenario_cycle(VALIDATION_SCENARIO_CYCLE, VALIDATION_CHUNK_STEPS, VALIDATION_TRAINING_STEPS, 4242)
        data = align_events(run.sensors, run.events)
    evidence = evidence_for_engine_data(data, engine.window.roles, engine.get_graph(), engine.model)
    assert evidence is not None
    true_edges, reached = _true_relations()
    by_pair = {(pair.lever, pair.variable): pair for pair in evidence.pairs}
    true_lever_edges = [pair for key, pair in by_pair.items() if key in true_edges]
    without_path = [pair for (lever, variable), pair in by_pair.items() if variable not in reached[lever]]
    verified = [pair for pair in true_lever_edges if pair.status == "verified"]
    with_effect = [pair for pair in without_path if pair.significant]
    print(
        f"{dataset}: {len(verified)} of {len(true_lever_edges)} true lever edges verified; "
        f"{len(with_effect)} of {len(without_path)} pairs without a true path show an effect; "
        f"clean changes {evidence.events_per_lever}"
    )
    assert len(true_lever_edges) == 9 and len(verified) == len(true_lever_edges)
    assert without_path and not with_effect
    assert evidence.counts["contradicted"] == 0
