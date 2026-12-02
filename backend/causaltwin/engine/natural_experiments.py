"""Natural experiments: logged operator setpoint changes used as interventions (an event study).

Causal discovery infers cause and effect from observational data. A setpoint change is different: an
operator moved one lever on purpose, which is an intervention. Measuring what followed many such
changes gives evidence that does not depend on the discovery method at all, so it can confirm or
contradict the discovered edges ("verified by intervention").

Method (all settings in config.py, NATURAL_EXPERIMENT_*):

1. **Setpoint changes.** A lever's step from one row to the next that is larger than
   NATURAL_EXPERIMENT_CHANGE_Z robust standard deviations of its usual steps is a setpoint change
   (small operator adjustments stay below that). An event-log column `event_setpoint_change`, if
   present, adds the rows it marks. Exactly one lever must jump at the change.
2. **Clean windows.** The window runs from NATURAL_EXPERIMENT_PRE_STEPS before to
   NATURAL_EXPERIMENT_POST_STEPS after the change. It is not used if another setpoint change, a
   maintenance-type event (NATURAL_EXPERIMENT_BLOCKING_EVENTS) or a machine stop falls inside it. For
   one variable an event is also skipped if that variable jumps by more than ROBUST_OUTLIER_Z robust
   standard deviations inside the window (for example a tool chip), the same rule discovery uses.
3. **Event study.** For each event and variable, a straight line is fitted to the variable over the
   steps before the change; the deviation from that line's extrapolation is measured at each step after
   the change. The lever's change is the mean of its post-change values minus the mean of its pre-change
   values.
4. **Pooling.** Across events, the effect per unit lever change is the least-squares slope of the
   deviation on the lever change, through the origin (large changes weigh most; nothing is divided by a
   small change). Its interval comes from the spread of the events around that slope (t distribution),
   at the family-wise level NATURAL_EXPERIMENT_ALPHA, Bonferroni-corrected over all tested pairs. The
   summary effect uses each event's mean deviation over lags 1..POST; the curve repeats this per lag.
5. **Comparison with the graph.** The fitted model's response to the same unit step (deterministic, no
   noise), averaged the same way, gives the expected sign. A direct edge is "verified" if the measured
   effect is significant with that sign, "contradicted" if significant with the opposite sign, "not
   detected" if not significant, "not testable" with too few events. A pair with no causal path in the
   graph should show nothing ("no effect"); a significant one is reported as an "unexplained effect".
   Pairs linked only through other variables ("indirect path") are classified the same way as edges but
   are not counted as edges.

Assumption: in the few steps around a clean change nothing else moved the variable apart from its own
trend and noise. Operators may change setpoints in response to the machine's state; the pre-change
trend absorbs slow drifts but not a reaction to a sudden change.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from causaltwin.config import (
    EVENT_INDICATOR_PREFIX,
    NATURAL_EXPERIMENT_ALPHA,
    NATURAL_EXPERIMENT_BLOCKING_EVENTS,
    NATURAL_EXPERIMENT_CHANGE_Z,
    NATURAL_EXPERIMENT_CURVE_FIRST_LAG,
    NATURAL_EXPERIMENT_MIN_EVENTS,
    NATURAL_EXPERIMENT_POST_STEPS,
    NATURAL_EXPERIMENT_PRE_STEPS,
    ROBUST_OUTLIER_Z,
)
from causaltwin.engine.causal_model import CausalModel
from causaltwin.engine.root_cause import ancestors_of
from causaltwin.engine.schemas import CausalGraph, EventStudyPoint, InterventionalEvidence, InterventionPairEvidence

METHOD = (
    "Event study of logged setpoint changes: deviation from each variable's pre-change trend, pooled across "
    "clean changes as a slope per unit lever change, Bonferroni-corrected intervals"
)
SETPOINT_EVENT = "setpoint_change"


def _robust_sd(values: np.ndarray) -> float:
    """1.4826 x the median absolute deviation of the finite values (0 if there are none)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(finite - np.median(finite))))


@dataclass
class SetpointChanges:
    """Clean setpoint changes per lever (row numbers) and how many candidates were excluded."""

    rows: dict[str, list[int]]
    n_candidates: int
    n_excluded: int


def find_setpoint_changes(data: pd.DataFrame, levers: list[str]) -> SetpointChanges:
    """Rows where exactly one lever jumps and the surrounding window is undisturbed."""
    pre, post = NATURAL_EXPERIMENT_PRE_STEPS, NATURAL_EXPERIMENT_POST_STEPS
    n_rows = len(data)
    jumped: dict[str, np.ndarray] = {}
    for lever in levers:
        steps = np.diff(data[lever].to_numpy(dtype=float), prepend=np.nan)
        scale = _robust_sd(steps)
        jumped[lever] = (np.abs(steps) > NATURAL_EXPERIMENT_CHANGE_Z * scale) if scale > 0 else np.zeros(n_rows, bool)
    any_change = np.any([jumped[lever] for lever in levers], axis=0) if levers else np.zeros(n_rows, bool)
    logged = f"{EVENT_INDICATOR_PREFIX}{SETPOINT_EVENT}"
    if logged in data:
        any_change |= data[logged].to_numpy() == 1
    disrupted = np.zeros(n_rows, dtype=bool)
    for event in NATURAL_EXPERIMENT_BLOCKING_EVENTS:
        column = f"{EVENT_INDICATOR_PREFIX}{event}"
        if column in data:
            disrupted |= data[column].to_numpy() == 1
    if "machine_running" in data:
        disrupted |= data["machine_running"].to_numpy() != 1
    for lever in levers:
        disrupted |= ~np.isfinite(data[lever].to_numpy(dtype=float))

    rows: dict[str, list[int]] = {lever: [] for lever in levers}
    candidates = np.flatnonzero(any_change)
    for row in candidates:
        if row < pre or row + post >= n_rows:
            continue
        window = slice(row - pre, row + post + 1)
        others = any_change[window].copy()
        others[pre] = False
        changed = [lever for lever in levers if jumped[lever][row]]
        if disrupted[window].any() or others.any() or len(changed) != 1:
            continue
        rows[changed[0]].append(int(row))
    used = sum(len(values) for values in rows.values())
    return SetpointChanges(rows=rows, n_candidates=int(candidates.size), n_excluded=int(candidates.size) - used)


@dataclass
class PairMeasurement:
    """The pooled event study of one lever on one variable."""

    n_events: int
    effect: float | None
    lower: float | None
    upper: float | None
    p_value: float | None
    curve: list[EventStudyPoint]


def _pooled_slope(changes: np.ndarray, deviations: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """Least-squares slope through the origin, its interval half-width and two-sided p-value."""
    sum_squares = float(changes @ changes)
    slope = float(changes @ deviations) / sum_squares
    residuals = deviations - slope * changes
    degrees = changes.size - 1
    standard_error = float(np.sqrt((residuals @ residuals) / degrees / sum_squares))
    if standard_error == 0.0:
        return slope, 0.0, 0.0 if slope != 0.0 else 1.0
    half_width = float(stats.t.ppf(1.0 - alpha / 2.0, degrees)) * standard_error
    p_value = float(2.0 * stats.t.sf(abs(slope) / standard_error, degrees))
    return slope, half_width, p_value


def measure_lever_effects(
    data: pd.DataFrame, levers: list[str], variables: list[str], changes: SetpointChanges | None = None
) -> dict[tuple[str, str], PairMeasurement]:
    """The event study of every lever on every variable (see the module docstring)."""
    pre, post = NATURAL_EXPERIMENT_PRE_STEPS, NATURAL_EXPERIMENT_POST_STEPS
    changes = changes or find_setpoint_changes(data, levers)
    n_pairs = max(1, len(levers) * len(variables))
    alpha = NATURAL_EXPERIMENT_ALPHA / n_pairs
    lags = list(range(NATURAL_EXPERIMENT_CURVE_FIRST_LAG, post + 1))
    before = np.arange(-pre, 0)
    results: dict[tuple[str, str], PairMeasurement] = {}
    for lever in levers:
        lever_values = data[lever].to_numpy(dtype=float)
        for variable in variables:
            values = data[variable].to_numpy(dtype=float)
            jump_limit = ROBUST_OUTLIER_Z * _robust_sd(np.diff(values))
            steps = np.abs(np.diff(values, prepend=np.nan))
            lever_changes, by_lag = [], []
            for row in changes.rows[lever]:
                window_values = values[row - pre : row + post + 1]
                if not np.isfinite(window_values).all():
                    continue
                if jump_limit > 0 and np.nanmax(steps[row - pre + 1 : row + post + 1]) > jump_limit:
                    continue  # a rare jump of this variable inside the window
                slope, intercept = np.polyfit(before, values[row - pre : row], 1)
                lever_changes.append(lever_values[row : row + post + 1].mean() - lever_values[row - pre : row].mean())
                by_lag.append([values[row + lag] - (intercept + slope * lag) for lag in lags])
            n_events = len(lever_changes)
            if n_events < NATURAL_EXPERIMENT_MIN_EVENTS:
                results[(lever, variable)] = PairMeasurement(n_events, None, None, None, None, [])
                continue
            change_array, deviation_array = np.array(lever_changes), np.array(by_lag)
            after = [position for position, lag in enumerate(lags) if lag >= 1]
            effect, half_width, p_value = _pooled_slope(change_array, deviation_array[:, after].mean(axis=1), alpha)
            curve = []
            for position, lag in enumerate(lags):
                lag_effect, lag_half, _ = _pooled_slope(change_array, deviation_array[:, position], alpha)
                curve.append(
                    EventStudyPoint(
                        lag=lag, effect=lag_effect, lower=lag_effect - lag_half, upper=lag_effect + lag_half
                    )
                )
            results[(lever, variable)] = PairMeasurement(
                n_events, effect, effect - half_width, effect + half_width, p_value, curve
            )
    return results


def model_step_response(model: CausalModel, lever: str, horizon: int) -> dict[str, np.ndarray]:
    """Each endogenous variable's response at lags 1..horizon to a unit step in `lever` (no noise)."""
    from causaltwin.engine.whatif import _evaluation_order

    index = {name: position for position, name in enumerate(model.variables)}
    start = max(model.max_lag, 1)
    deviation = np.zeros((start + horizon + 1, len(model.variables)))
    deviation[start:, index[lever]] = 1.0
    order = _evaluation_order(model)
    for row in range(start, start + horizon + 1):
        for name in order:
            equation = model.equations[name]
            deviation[row, index[name]] = sum(
                coefficient * deviation[row - lag, index[cause]]
                for (cause, lag), coefficient in zip(equation.terms, equation.coefficients, strict=True)
            )
    return {name: deviation[start + 1 : start + horizon + 1, index[name]] for name in model.equations}


def _classify(measurement: PairMeasurement, predicted: float | None, relation: str) -> tuple[str, bool, str]:
    """Status, significance and a one-sentence explanation for one pair."""
    if measurement.effect is None or measurement.lower is None or measurement.upper is None:
        return "not_testable", False, f"Only {measurement.n_events} clean setpoint changes; too few to test."
    significant = measurement.lower > 0 or measurement.upper < 0
    interval = f"{measurement.effect:+.3g} per unit ({measurement.lower:+.3g} to {measurement.upper:+.3g})"
    if relation == "no_path":
        if significant:
            return (
                "unexplained_effect",
                True,
                (
                    f"No causal path in the graph, but {measurement.n_events} setpoint changes show an effect of "
                    f"{interval}: the graph may miss a link, or the changes coincide with something else."
                ),
            )
        return "no_effect", False, f"No causal path in the graph, and no effect measured: {interval}."
    if not significant:
        return (
            "not_detected",
            False,
            (f"{measurement.n_events} setpoint changes show no clear effect within the window: {interval}."),
        )
    expected_sign = np.sign(predicted) if predicted else 0.0
    if expected_sign != 0 and np.sign(measurement.effect) != expected_sign:
        return (
            "contradicted",
            True,
            (
                f"{measurement.n_events} setpoint changes show {interval}, the opposite sign of the model's prediction "
                f"({predicted:+.3g})."
            ),
        )
    return (
        "verified",
        True,
        (
            f"{measurement.n_events} setpoint changes show {interval}, matching the model's predicted direction"
            + (f" ({predicted:+.3g})." if predicted is not None else ".")
        ),
    )


def interventional_evidence(
    measurements: dict[tuple[str, str], PairMeasurement],
    changes: SetpointChanges,
    graph: CausalGraph,
    model: CausalModel | None,
) -> InterventionalEvidence:
    """Compare the measured effects with the discovered graph and the fitted model."""
    direct = {(edge.cause, edge.effect) for edge in graph.edges if not edge.is_self_loop}
    responses = (
        {lever: model_step_response(model, lever, NATURAL_EXPERIMENT_POST_STEPS) for lever in changes.rows}
        if model is not None
        else {}
    )
    pairs = []
    for (lever, variable), measurement in measurements.items():
        if (lever, variable) in direct:
            relation = "direct_edge"
        elif lever in ancestors_of(graph, variable):
            relation = "indirect_path"
        else:
            relation = "no_path"
        response = responses.get(lever, {}).get(variable)
        predicted = float(response.mean()) if response is not None else None
        status, significant, explanation = _classify(measurement, predicted, relation)
        pairs.append(
            InterventionPairEvidence(
                lever=lever,
                variable=variable,
                n_events=measurement.n_events,
                effect=measurement.effect,
                lower=measurement.lower,
                upper=measurement.upper,
                p_value=measurement.p_value,
                significant=significant,
                predicted_effect=predicted,
                relation=relation,  # type: ignore[arg-type]
                status=status,  # type: ignore[arg-type]
                explanation=explanation,
                curve=measurement.curve,
            )
        )
    edges = [pair for pair in pairs if pair.relation == "direct_edge"]
    unlinked = [pair for pair in pairs if pair.relation == "no_path"]
    counts = {
        "direct_edges": len(edges),
        "verified": sum(pair.status == "verified" for pair in edges),
        "contradicted": sum(pair.status == "contradicted" for pair in edges),
        "not_detected": sum(pair.status == "not_detected" for pair in edges),
        "not_testable": sum(pair.status == "not_testable" for pair in edges),
        "no_path_pairs": len(unlinked),
        "unexplained_effects": sum(pair.status == "unexplained_effect" for pair in unlinked),
    }
    notes = [
        "A setpoint change is an intervention by the operator, so this evidence does not depend on causal "
        "discovery. It measures total effects within a few steps: a direct edge with a slow effect can show "
        "nothing yet, and an indirect path can show an effect without a direct edge.",
    ]
    return InterventionalEvidence(
        pairs=pairs,
        events_per_lever={lever: len(rows) for lever, rows in changes.rows.items()},
        n_candidate_changes=changes.n_candidates,
        n_excluded_changes=changes.n_excluded,
        counts=counts,
        settings={
            "pre_steps": NATURAL_EXPERIMENT_PRE_STEPS,
            "post_steps": NATURAL_EXPERIMENT_POST_STEPS,
            "change_z": NATURAL_EXPERIMENT_CHANGE_Z,
            "family_alpha": NATURAL_EXPERIMENT_ALPHA,
            "min_events": NATURAL_EXPERIMENT_MIN_EVENTS,
        },
        method=METHOD,
        notes=notes,
    )


def evidence_for_engine_data(
    data: pd.DataFrame, roles: dict[str, str], graph: CausalGraph, model: CausalModel | None
) -> InterventionalEvidence | None:
    """The whole analysis for a dataset whose columns have roles; None if there is no lever or sensor."""
    levers = [name for name, role in roles.items() if role == "control" and name in data]
    variables = [name for name, role in roles.items() if role == "sensor" and name in data]
    if not levers or not variables:
        return None
    changes = find_setpoint_changes(data, levers)
    return interventional_evidence(measure_lever_effects(data, levers, variables, changes), changes, graph, model)
