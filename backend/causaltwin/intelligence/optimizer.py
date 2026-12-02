"""Cost-aware intervention optimizer: the smallest, cheapest change that prevents failure.

Search: every single lever from -30% to +30% in 2% steps, every pair of levers on a 5%
grid, and a tool change (a maintenance action on the tool_wear state). All candidates are
scored at once with the batched what-if evaluator (100 rollouts, common random numbers);
the top 5 are re-evaluated with 200 rollouts and independent noise. The goal is the
lowest-cost candidate whose predicted risk is below the target; if none reaches it, the
one with the largest risk reduction is returned, and the explanation says so.

Planning margin: the search ranks against target * OPTIMIZER_PLANNING_MARGIN. Choosing the
cheapest of about 900 noisy estimates that pass a threshold favours estimates that came
out too low (the winner's curse); without the margin, 40% of benchmark recommendations
predicted to meet the 10% target ended at 10.7-15% true risk. Costs are illustrative units.

Selection rule (Phase 7, OPTIMIZER_SELECTION_RULE): with "confidence", an option qualifies only if
at least OPTIMIZER_REQUIRED_CONFIDENCE of its rollouts end at or below the target, so an option
whose average looks good but whose spread reaches well above the target is not chosen. "margin" is
the rule described above, kept for comparison. Besides the cheapest qualifying option, the result
names the smallest single-lever change that qualifies (the minimum effective change), the lever
whose best single change helps least, and a one-sentence headline in the form "Reducing X by 7% is
predicted to cut failure risk from A to B within 5 minutes; changing Z gives negligible improvement."

Domains (Phase 7, task C5): the levers, their ranges and costs, and the maintenance action come from a
DomainSpec (the spindle's by default). The cloud service has no maintenance action, so its search is
the single-lever and lever-pair grid only.
"""

import heapq
import itertools
import math
import time

import numpy as np

from causaltwin.config import (
    ACT_BY_STEP_DELAY,
    INEFFECTIVE_RISK_REDUCTION,
    OPTIMIZER_FINAL_ROLLOUTS,
    OPTIMIZER_FINAL_SEED,
    OPTIMIZER_PAIR_STEP_PCT,
    OPTIMIZER_PLANNING_MARGIN,
    OPTIMIZER_REQUIRED_CONFIDENCE,
    OPTIMIZER_SEARCH_ROLLOUTS,
    OPTIMIZER_SEED,
    OPTIMIZER_SELECTION_RULE,
    OPTIMIZER_SELECTION_RULES,
    OPTIMIZER_SINGLE_STEP_PCT,
    OPTIMIZER_TARGET_RISK,
    OPTIMIZER_TOP_K,
    SECONDS_PER_STEP,
    WHATIF_INTERVAL_PERCENTILES,
)
from causaltwin.domains import CNC_DOMAIN, DomainSpec
from causaltwin.engine.causal_model import CausalModel
from causaltwin.engine.root_cause import ancestors_of
from causaltwin.engine.schemas import CausalGraph, Intervention, RiskEstimate
from causaltwin.engine.twin import CausalTwinEngine
from causaltwin.engine.whatif import batch_failure_risk
from causaltwin.intelligence.schemas import (
    ActBy,
    CandidateResult,
    DoseCurve,
    DosePoint,
    DoseResponse,
    IneffectiveLever,
    LeverChange,
    MinimumEffectiveChange,
    Recommendation,
    RecommendationConfidence,
)
from causaltwin.utils.formatting import format_value
from causaltwin.utils.timing import timed_step

TOOL_STATE = "tool_wear"  # the spindle's maintenance state (see CNC_DOMAIN.maintenance)
OUTCOME = "failure"
SYMPTOM_TEST_PCT = -30.0  # how much a symptom is reduced when testing whether acting on it helps


class _Candidate:
    """An option before evaluation."""

    def __init__(
        self, label: str, changes: list[LeverChange], tool_change: bool, domain: DomainSpec = CNC_DOMAIN
    ) -> None:
        """Store the option and derive its interventions and cost (tool_change = the domain's maintenance)."""
        self.label = label
        self.changes = changes
        self.tool_change = tool_change
        self.interventions = [Intervention(variable=c.lever, change_type="set", value=c.to_value) for c in changes]
        maintenance = domain.maintenance
        if tool_change:
            if maintenance is None:
                raise ValueError(f"The {domain.label} domain has no maintenance action")
            self.interventions.append(Intervention(variable=maintenance.state_variable, change_type="reset", value=0.0))
        self.cost = sum(domain.levers[c.lever].cost_per_pct * abs(c.change_pct) for c in changes)
        self.cost += maintenance.cost if tool_change and maintenance is not None else 0.0


def _percent_grid(step_pct: float, max_pct: float) -> list[float]:
    """Non-zero percent changes from -max to +max."""
    count = int(round(max_pct / step_pct))
    return [step_pct * k for k in range(-count, count + 1) if k != 0]


def _lever_change(lever: str, current: float, percent: float, domain: DomainSpec = CNC_DOMAIN) -> LeverChange | None:
    """A lever change clipped to the lever's allowed range (None if it changes nothing)."""
    settings = domain.levers[lever]
    target = min(settings.maximum, max(settings.minimum, current * (1.0 + percent / 100.0)))
    if current == 0 or abs(target - current) / abs(current) < 0.005:
        return None
    return LeverChange(
        lever=lever, from_value=current, to_value=target, change_pct=100.0 * (target - current) / current
    )


def build_candidates(current: dict[str, float], levers: list[str], domain: DomainSpec = CNC_DOMAIN) -> list[_Candidate]:
    """No action, single-lever grid, lever-pair grid, and the domain's maintenance action (a tool change)."""
    candidates = [_Candidate("no action", [], False, domain)]
    seen: set[tuple[tuple[str, float], ...]] = set()
    for lever in levers:
        max_pct = domain.levers[lever].max_change_pct
        for percent in _percent_grid(OPTIMIZER_SINGLE_STEP_PCT, max_pct):
            change = _lever_change(lever, current[lever], percent, domain)
            if change is None or ((lever, round(change.to_value, 6)),) in seen:
                continue
            seen.add(((lever, round(change.to_value, 6)),))
            candidates.append(_Candidate(f"{lever} {change.change_pct:+.0f}%", [change], False, domain))
    for first, second in itertools.combinations(levers, 2):
        for first_pct in _percent_grid(OPTIMIZER_PAIR_STEP_PCT, domain.levers[first].max_change_pct):
            for second_pct in _percent_grid(OPTIMIZER_PAIR_STEP_PCT, domain.levers[second].max_change_pct):
                first_change = _lever_change(first, current[first], first_pct, domain)
                second_change = _lever_change(second, current[second], second_pct, domain)
                if first_change is None or second_change is None:
                    continue
                key = ((first, round(first_change.to_value, 6)), (second, round(second_change.to_value, 6)))
                if key in seen:
                    continue
                seen.add(key)
                label = f"{first} {first_change.change_pct:+.0f}%, {second} {second_change.change_pct:+.0f}%"
                candidates.append(_Candidate(label, [first_change, second_change], False, domain))
    if domain.maintenance is not None:
        candidates.append(_Candidate(domain.maintenance.label, [], True, domain))
    return candidates


def _ranking_key(risk: float, cost: float, target: float) -> tuple[int, float, float]:
    """Options that reach the target first (cheapest first), then the rest by risk."""
    if risk <= target:
        return (0, cost, risk)
    return (1, risk, cost)


def qualifies(risk: float, share_below_target: float, target_risk: float, rule: str) -> bool:
    """Whether an option counts as reaching the target under a selection rule.

    "confidence": at least OPTIMIZER_REQUIRED_CONFIDENCE of the rollouts end at or below the target.
    "margin": the mean risk is at or below target * OPTIMIZER_PLANNING_MARGIN.
    """
    if rule == "confidence":
        return share_below_target >= OPTIMIZER_REQUIRED_CONFIDENCE
    return risk <= target_risk * OPTIMIZER_PLANNING_MARGIN


def _selection_key(
    risk: float, share_below_target: float, cost: float, target_risk: float, rule: str
) -> tuple[int, float, float]:
    """Qualifying options first (cheapest first), then the rest by mean risk."""
    if qualifies(risk, share_below_target, target_risk, rule):
        return (0, cost, risk)
    return (1, risk, cost)


def shortest_lag_path(graph: CausalGraph, source: str, target: str = OUTCOME) -> tuple[list[str], int] | None:
    """Directed causal path from source to target with the smallest total lag (Dijkstra)."""
    edges = [edge for edge in graph.edges if not edge.is_self_loop and edge.oriented]
    queue: list[tuple[int, str, list[str]]] = [(0, source, [source])]
    best: dict[str, int] = {}
    while queue:
        total, node, path = heapq.heappop(queue)
        if node == target:
            return path, total
        if node in best and best[node] <= total:
            continue
        best[node] = total
        for edge in edges:
            if edge.cause == node and edge.effect not in path:
                heapq.heappush(queue, (total + edge.lag, edge.effect, [*path, edge.effect]))
    return None


def _confidence(
    engine: CausalTwinEngine, paths: list[list[str]], risk_before: RiskEstimate, risk_after: RiskEstimate
) -> RecommendationConfidence:
    """Combine path edge confidence, interval tightness, and equation validation accuracy."""
    graph = engine.get_graph()
    edge_confidence = {(edge.cause, edge.effect): edge.confidence for edge in graph.edges}
    path_values = [edge_confidence.get((path[i], path[i + 1])) or 0.0 for path in paths for i in range(len(path) - 1)]
    path_score = min(path_values) if path_values else None
    width = risk_after.upper - risk_after.lower
    interval_score = float(np.clip(1.0 - width / max(risk_before.probability, 0.01), 0.0, 1.0))
    cards = {card.variable: card for card in engine.get_model_cards()}
    validation_values = []
    for path in paths:
        for node in path[1:]:
            card = cards.get(node)
            if card is None:
                continue
            if card.kind == "logistic" and card.auc_holdout is not None:
                validation_values.append(float(np.clip((card.auc_holdout - 0.5) * 2.0, 0.0, 1.0)))
            elif card.r_squared_holdout is not None:
                validation_values.append(float(np.clip(card.r_squared_holdout, 0.0, 1.0)))
    validation_score = float(np.mean(validation_values)) if validation_values else None
    components = [value for value in (path_score, interval_score, validation_score) if value is not None]
    combined = float(np.prod(components) ** (1.0 / len(components))) if components else None
    explanation = (
        f"Path edges found in at least {path_score:.0%} of bootstrap resamples; "
        if path_score is not None
        else "No causal path to failure; "
    ) + (
        f"predicted risk interval {risk_after.lower:.1%}-{risk_after.upper:.1%} (interval score {interval_score:.2f}); "
        + (
            f"held-out accuracy of the equations on the path {validation_score:.2f}."
            if validation_score is not None
            else "no equation accuracy available."
        )
    )
    return RecommendationConfidence(
        path_edge_confidence=path_score,
        interval_score=interval_score,
        validation_score=validation_score,
        combined=combined,
        explanation=explanation,
    )


def _side_effects(changes: list[LeverChange], tool_change: bool, domain: DomainSpec = CNC_DOMAIN) -> list[str]:
    """Plain-language side effects of the chosen action."""
    effects = []
    for change in changes:
        costs = domain.levers[change.lever]
        template = costs.side_effect_increase if change.change_pct > 0 else costs.side_effect_decrease
        effects.append(f"{change.lever}: " + template.format(pct=abs(change.change_pct)))
    if tool_change and domain.maintenance is not None:
        effects.append(domain.maintenance.side_effect)
    return effects


def recommend(
    engine: CausalTwinEngine,
    history: np.ndarray,
    target_risk: float = OPTIMIZER_TARGET_RISK,
    horizon: int | None = None,
    levers: list[str] | None = None,
    selection_rule: str | None = None,
    domain: DomainSpec = CNC_DOMAIN,
) -> Recommendation:
    """Search all candidate interventions and return the recommendation with the full table.

    `selection_rule` ("confidence" or "margin") overrides OPTIMIZER_SELECTION_RULE, for comparisons.
    `domain` supplies the levers, their ranges and costs, and the maintenance action (the spindle's by default).
    """
    model = engine._require_fitted()
    if model.failure is None:
        raise ValueError("No failure model is available, so no risk-based recommendation can be made")
    rule = selection_rule or OPTIMIZER_SELECTION_RULE
    if rule not in OPTIMIZER_SELECTION_RULES:
        raise ValueError(f"Unknown selection rule {rule!r}; use one of {OPTIMIZER_SELECTION_RULES}")
    horizon = horizon or engine.settings.whatif_horizon
    lever_names = [lever for lever in (levers or list(domain.lever_names)) if lever in model.variables]
    with timed_step("recommend", "Searched candidate interventions") as timer:
        start_time = time.perf_counter()
        current = {name: float(history[-1, model.variables.index(name)]) for name in model.variables}
        candidates = build_candidates(current, lever_names, domain)
        causal_ancestors = ancestors_of(engine.get_graph(), OUTCOME)
        symptoms = [
            name
            for name, correlation in engine.failure_correlations.items()
            if abs(correlation) >= engine.settings.symptom_threshold and name not in causal_ancestors
        ]
        symptom_candidates = [
            [Intervention(variable=name, change_type="percent", value=SYMPTOM_TEST_PCT)] for name in symptoms
        ]
        evaluation = batch_failure_risk(
            model,
            history,
            [c.interventions for c in candidates] + symptom_candidates,
            horizon,
            OPTIMIZER_SEARCH_ROLLOUTS,
            OPTIMIZER_SEED,
            WHATIF_INTERVAL_PERCENTILES,
            engine.settings.whatif_exogenous_mode,
        )
        risks = evaluation["risk"]
        n_candidates = len(candidates)
        shares = (evaluation["per_rollout_risk"][:n_candidates] <= target_risk).mean(axis=1)
        baseline_risk = float(risks[0])
        order = sorted(
            range(n_candidates),
            key=lambda i: _selection_key(float(risks[i]), float(shares[i]), candidates[i].cost, target_risk, rule),
        )

        # Minimum effective change: the smallest single-lever change that qualifies in the search.
        single_lever = [i for i, c in enumerate(candidates) if len(c.changes) == 1 and not c.tool_change]
        qualifying_singles = [
            i for i in single_lever if qualifies(float(risks[i]), float(shares[i]), target_risk, rule)
        ]
        smallest = (
            min(qualifying_singles, key=lambda i: (abs(candidates[i].changes[0].change_pct), float(risks[i])))
            if qualifying_singles
            else None
        )

        # Re-evaluate the top candidates (and the minimum effective change) with more rollouts and
        # INDEPENDENT noise, and choose among the top candidates.
        finalists = [i for i in order if i != 0][:OPTIMIZER_TOP_K]
        rechecked = finalists + ([smallest] if smallest is not None and smallest not in finalists else [])
        final = batch_failure_risk(
            model,
            history,
            [[]] + [candidates[i].interventions for i in rechecked],
            horizon,
            OPTIMIZER_FINAL_ROLLOUTS,
            OPTIMIZER_FINAL_SEED,
            WHATIF_INTERVAL_PERCENTILES,
            engine.settings.whatif_exogenous_mode,
        )
        final_shares = (final["per_rollout_risk"] <= target_risk).mean(axis=1)
        final_risk = {
            i: RiskEstimate(
                probability=float(final["risk"][k + 1]),
                lower=float(final["risk_lower"][k + 1]),
                upper=float(final["risk_upper"][k + 1]),
            )
            for k, i in enumerate(rechecked)
        }
        final_share = {i: float(final_shares[k + 1]) for k, i in enumerate(rechecked)}
        chosen = min(
            finalists,
            key=lambda i: _selection_key(
                final_risk[i].probability, final_share[i], candidates[i].cost, target_risk, rule
            ),
        )
        risk_before = RiskEstimate(
            probability=float(final["risk"][0]),
            lower=float(final["risk_lower"][0]),
            upper=float(final["risk_upper"][0]),
        )
        risk_after = final_risk[chosen]
        action_needed = risk_before.probability > target_risk
        meets_target = risk_after.probability <= target_risk
        if action_needed and risk_after.probability >= risk_before.probability:
            action_needed = False  # nothing helps; do not recommend a costly change that does nothing
        chosen_candidate = candidates[chosen] if action_needed else candidates[0]

        table = [
            CandidateResult(
                rank=rank + 1,
                label=candidates[i].label,
                changes=candidates[i].changes,
                tool_change=candidates[i].tool_change,
                risk=float(risks[i]),
                risk_lower=float(evaluation["risk_lower"][i]),
                risk_upper=float(evaluation["risk_upper"][i]),
                risk_reduction=baseline_risk - float(risks[i]),
                cost=candidates[i].cost,
                meets_target=bool(risks[i] <= target_risk),
                share_below_target=float(shares[i]),
            )
            for rank, i in enumerate(order)
        ]
        ineffective = _ineffective(candidates, risks, baseline_risk, lever_names, symptoms, risks[len(candidates) :])
        least_effective = _least_effective_lever(candidates, risks, baseline_risk, lever_names)
        minimum_change = (
            None
            if smallest is None
            else MinimumEffectiveChange(
                change=candidates[smallest].changes[0],
                risk=final_risk[smallest],
                share_below_target=final_share[smallest],
                cost=candidates[smallest].cost,
                meets_target=qualifies(final_risk[smallest].probability, final_share[smallest], target_risk, rule),
            )
        )

        maintenance_state = [domain.maintenance.state_variable] if domain.maintenance is not None else []
        sources = [c.lever for c in chosen_candidate.changes] + (
            maintenance_state if chosen_candidate.tool_change else []
        )
        found_paths = [p for p in (shortest_lag_path(engine.get_graph(), source) for source in sources) if p]
        paths = [path for path, _ in found_paths]
        time_to_effect = min((lag for _, lag in found_paths), default=None)
        if not action_needed:
            risk_after = risk_before
            meets_target = risk_before.probability <= target_risk
        confidence = _confidence(engine, paths, risk_before, risk_after)
        explanation = _explanation(
            chosen_candidate, risk_before, risk_after, target_risk, meets_target, action_needed, paths, time_to_effect
        )
        headline = _headline(
            chosen_candidate,
            risk_before,
            risk_after,
            target_risk,
            meets_target,
            action_needed,
            horizon,
            least_effective,
        )
        act_by = (
            _act_by(engine, model, history, chosen_candidate, horizon, target_risk)
            if action_needed and meets_target
            else None
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        timer.details.update({"candidates": len(candidates), "chosen": chosen_candidate.label})
    return Recommendation(
        action_type="none" if not action_needed else ("tool_change" if chosen_candidate.tool_change else "levers"),
        changes=chosen_candidate.changes,
        tool_change=chosen_candidate.tool_change,
        risk_before=risk_before,
        risk_after=risk_after,
        target_risk=target_risk,
        meets_target=meets_target,
        cost=chosen_candidate.cost,
        side_effects=_side_effects(chosen_candidate.changes, chosen_candidate.tool_change, domain),
        time_to_effect_steps=time_to_effect,
        time_to_effect_seconds=None if time_to_effect is None else time_to_effect * SECONDS_PER_STEP,
        causal_paths=[" -> ".join(path) for path in paths],
        confidence=confidence,
        explanation=explanation,
        candidates=table,
        ineffective=ineffective,
        n_candidates=len(candidates),
        search_ms=elapsed_ms,
        headline=headline,
        selection_rule=rule,
        share_below_target=final_share[chosen] if action_needed else None,
        minimum_effective_change=minimum_change,
        least_effective_lever=least_effective,
        act_by=act_by,
    )


def _act_by(
    engine: CausalTwinEngine,
    model: CausalModel,
    history: np.ndarray,
    candidate: _Candidate,
    horizon: int,
    target_risk: float,
) -> ActBy:
    """How long the chosen action can wait and still meet the target (Phase 7, task C2).

    The same action is started 0, ACT_BY_STEP_DELAY, 2 x ACT_BY_STEP_DELAY, ... steps into the horizon,
    and the risk of a failure within the horizon from now is evaluated with the finalists' rollouts
    (same seed and count, so the immediate start reproduces the recommendation's risk). The deadline is
    the last delay before the first one that misses the target.
    """
    delays = list(range(0, horizon + 1, ACT_BY_STEP_DELAY))
    delayed = [
        [intervention.model_copy(update={"start_step": delay}) for intervention in candidate.interventions]
        for delay in delays
    ]
    evaluation = batch_failure_risk(
        model,
        history,
        delayed,
        horizon,
        OPTIMIZER_FINAL_ROLLOUTS,
        OPTIMIZER_FINAL_SEED,
        WHATIF_INTERVAL_PERCENTILES,
        engine.settings.whatif_exogenous_mode,
    )
    risks = [float(risk) for risk in evaluation["risk"]]
    latest = None
    for delay, risk in zip(delays, risks, strict=True):
        if risk > target_risk:
            break
        latest = delay
    minutes = None if latest is None else latest * SECONDS_PER_STEP / 60.0
    if latest is None:
        sentence = "Act now: even started immediately, this fix only just reaches the target."
    elif latest == delays[-1]:
        sentence = (
            f"This fix still meets the target if it starts at any point in the next "
            f"{horizon * SECONDS_PER_STEP / 60.0:g} minutes."
        )
    elif latest == 0:
        sentence = f"Act now: started {ACT_BY_STEP_DELAY * SECONDS_PER_STEP:g} s later, this fix is no longer enough."
    else:
        sentence = f"Act within {minutes:g} minutes; after that, this fix is no longer enough."
    return ActBy(
        delays_steps=delays,
        risks=risks,
        latest_start_steps=latest,
        latest_start_seconds=None if latest is None else latest * SECONDS_PER_STEP,
        sentence=sentence,
    )


def dose_response(
    engine: CausalTwinEngine,
    history: np.ndarray,
    target_risk: float = OPTIMIZER_TARGET_RISK,
    horizon: int | None = None,
    selection_rule: str | None = None,
    domain: DomainSpec = CNC_DOMAIN,
) -> DoseResponse:
    """Predicted failure risk against each lever's percent change at the current state (task C2).

    Reuses the optimizer's single-lever grid (OPTIMIZER_SINGLE_STEP_PCT steps up to each lever's
    largest allowed change), seed and rollout count, so every point equals the corresponding row of the
    optimizer's candidate table. Each curve marks its smallest change that qualifies under the selection
    rule (the minimum effective change for that lever).
    """
    model = engine._require_fitted()
    if model.failure is None:
        raise ValueError("No failure model is available, so no risk curve can be computed")
    rule = selection_rule or OPTIMIZER_SELECTION_RULE
    horizon = horizon or engine.settings.whatif_horizon
    start_time = time.perf_counter()
    current = {name: float(history[-1, model.variables.index(name)]) for name in model.variables}
    levers = [lever for lever in domain.lever_names if lever in model.variables]
    grid: list[tuple[str, LeverChange]] = []
    for lever in levers:
        for percent in _percent_grid(OPTIMIZER_SINGLE_STEP_PCT, domain.levers[lever].max_change_pct):
            change = _lever_change(lever, current[lever], percent, domain)
            if change is not None and all(
                not (name == lever and abs(existing.to_value - change.to_value) < 1e-9) for name, existing in grid
            ):
                grid.append((lever, change))
    interventions: list[list[Intervention]] = [[]] + [
        [Intervention(variable=lever, change_type="set", value=change.to_value)] for lever, change in grid
    ]
    evaluation = batch_failure_risk(
        model,
        history,
        interventions,
        horizon,
        OPTIMIZER_SEARCH_ROLLOUTS,
        OPTIMIZER_SEED,
        WHATIF_INTERVAL_PERCENTILES,
        engine.settings.whatif_exogenous_mode,
    )
    shares = (evaluation["per_rollout_risk"] <= target_risk).mean(axis=1)
    # Already at or below the target: no change is needed, so no curve gets a "minimum effective change".
    no_change_needed = float(evaluation["risk"][0]) <= target_risk
    curves = []
    for lever in levers:
        points, qualifying = [], []
        for position, (name, change) in enumerate(grid):
            if name != lever:
                continue
            risk = float(evaluation["risk"][position + 1])
            points.append(
                DosePoint(
                    change_pct=change.change_pct,
                    value=change.to_value,
                    risk=risk,
                    lower=float(evaluation["risk_lower"][position + 1]),
                    upper=float(evaluation["risk_upper"][position + 1]),
                )
            )
            if qualifies(risk, float(shares[position + 1]), target_risk, rule):
                qualifying.append((abs(change.change_pct), risk, change.change_pct))
        # The smallest qualifying change, the lower risk first among equal sizes (as in recommend()).
        minimum_pct = min(qualifying)[2] if qualifying and not no_change_needed else None
        curves.append(
            DoseCurve(
                lever=lever,
                current_value=current[lever],
                points=sorted(points, key=lambda point: point.change_pct),
                minimum_effective_pct=minimum_pct,
            )
        )
    return DoseResponse(
        target_risk=target_risk,
        baseline_risk=float(evaluation["risk"][0]),
        no_change_needed=no_change_needed,
        horizon_steps=horizon,
        selection_rule=rule,
        curves=curves,
        computation_ms=(time.perf_counter() - start_time) * 1000.0,
    )


def _least_effective_lever(
    candidates: list[_Candidate], risks: np.ndarray, baseline_risk: float, levers: list[str]
) -> IneffectiveLever | None:
    """The lever whose best single change lowers the predicted risk least."""
    best: dict[str, float] = {}
    for i, candidate in enumerate(candidates):
        if len(candidate.changes) == 1 and not candidate.tool_change:
            lever = candidate.changes[0].lever
            best[lever] = max(best.get(lever, -math.inf), baseline_risk - float(risks[i]))
    usable = {lever: value for lever, value in best.items() if lever in levers}
    if not usable:
        return None
    lever, reduction = min(usable.items(), key=lambda item: item[1])
    negligible = reduction < INEFFECTIVE_RISK_REDUCTION
    return IneffectiveLever(
        variable=lever,
        best_risk_reduction=reduction,
        reason=(
            f"The best single change of {lever} lowers predicted risk by {reduction * 100:.1f} points"
            + (", a negligible improvement." if negligible else "; it is the lever that helps least.")
        ),
    )


def _percent_text(value: float) -> str:
    """0.343 -> "34%", 0.004 -> "under 1%"."""
    return "under 1%" if 0 < value < 0.005 else f"{value:.0%}"


def _action_phrase(candidate: _Candidate) -> str:
    """ "Reducing spindle_speed by 25% and increasing lube_rate by 25%", or "Changing the tool"."""
    parts = [
        f"{'increasing' if change.change_pct > 0 else 'reducing'} {change.lever} by {abs(change.change_pct):.0f}%"
        for change in candidate.changes
    ]
    if candidate.tool_change:
        parts.append("changing the tool")
    text = " and ".join(parts)
    return text[:1].upper() + text[1:]


def _headline(
    candidate: _Candidate,
    risk_before: RiskEstimate,
    risk_after: RiskEstimate,
    target: float,
    meets_target: bool,
    action_needed: bool,
    horizon: int,
    least_effective: IneffectiveLever | None,
) -> str:
    """The recommendation in one sentence, in the brief's form, with every number computed."""
    minutes = horizon * SECONDS_PER_STEP / 60.0
    window = f"within {minutes:g} minutes"
    before, after = _percent_text(risk_before.probability), _percent_text(risk_after.probability)
    if not action_needed:
        if risk_before.probability <= target:
            return (
                f"No change is needed: failure risk is predicted at {before} {window}, "
                f"at or below the {target:.0%} target."
            )
        return f"No evaluated change lowers the predicted failure risk ({before} {window}); consider maintenance."
    least = ""
    acted_on = {change.lever for change in candidate.changes}
    if least_effective is not None and least_effective.variable not in acted_on:
        change_text = f"{-least_effective.best_risk_reduction * 100:+.1f}"
        best_case = f"best case {'0.0' if change_text in ('-0.0', '+0.0') else change_text} points"
        least = (
            f"; changing {least_effective.variable} ({best_case}) gives negligible improvement"
            if least_effective.best_risk_reduction < INEFFECTIVE_RISK_REDUCTION
            else f"; changing {least_effective.variable} helps least ({best_case})"
        )
    action = _action_phrase(candidate)
    if meets_target:
        return f"{action} is predicted to cut failure risk from {before} to {after} {window}{least}."
    return (
        f"{action}, the largest reduction found, is predicted to cut failure risk from {before} to {after} {window}, "
        f"still above the {target:.0%} target{least}."
    )


def _ineffective(
    candidates: list[_Candidate],
    risks: np.ndarray,
    baseline_risk: float,
    levers: list[str],
    symptoms: list[str],
    symptom_risks: np.ndarray,
) -> list[IneffectiveLever]:
    """Levers whose best single change barely helps, and symptoms (acting on them does nothing)."""
    results = []
    for lever in levers:
        reductions = [
            baseline_risk - risks[i]
            for i, c in enumerate(candidates)
            if len(c.changes) == 1 and c.changes[0].lever == lever and not c.tool_change
        ]
        best = max(reductions, default=0.0)
        if best < INEFFECTIVE_RISK_REDUCTION:
            results.append(
                IneffectiveLever(
                    variable=lever,
                    best_risk_reduction=float(best),
                    reason=f"The best single change of {lever} lowers predicted risk by only {best:.1%}.",
                )
            )
    for name, risk in zip(symptoms, symptom_risks, strict=True):
        change = baseline_risk - float(risk)
        results.append(
            IneffectiveLever(
                variable=name,
                best_risk_reduction=change,
                reason=(
                    f"{name} has no causal path to failure: reducing it by {abs(SYMPTOM_TEST_PCT):.0f}% changes "
                    f"predicted risk by {change:+.1%}. It is a symptom, not a lever."
                ),
            )
        )
    return results


def _explanation(
    candidate: _Candidate,
    risk_before: RiskEstimate,
    risk_after: RiskEstimate,
    target: float,
    meets_target: bool,
    action_needed: bool,
    paths: list[list[str]],
    time_to_effect: int | None,
) -> str:
    """Plain-English summary of the recommendation."""
    before = f"{risk_before.probability:.1%} ({risk_before.lower:.1%}-{risk_before.upper:.1%})"
    if not action_needed:
        if risk_before.probability <= target:
            return (
                f"No action needed: predicted failure risk within the horizon is {before}, "
                f"below the {target:.0%} target."
            )
        return (
            f"Predicted failure risk is {before}, above the {target:.0%} target, but no evaluated change "
            f"lowers it. Consider maintenance; no lever change is recommended."
        )
    parts = [
        f"{c.lever} from {format_value(c.from_value)} to {format_value(c.to_value)} ({c.change_pct:+.0f}%)"
        for c in candidate.changes
    ]
    if candidate.tool_change:
        parts.append("change the tool")
    action = "; ".join(parts)
    after = f"{risk_after.probability:.1%} ({risk_after.lower:.1%}-{risk_after.upper:.1%})"
    goal = (
        f"below the {target:.0%} target; it is the cheapest evaluated option that reaches it"
        if meets_target
        else f"still above the {target:.0%} target: no evaluated option reaches it, so this is the largest reduction"
    )
    route = (
        f" Effect starts after about {time_to_effect} steps ({time_to_effect * SECONDS_PER_STEP:.0f} s) via "
        f"{'; '.join(' -> '.join(p) for p in paths)}."
        if time_to_effect is not None and not math.isnan(time_to_effect)
        else ""
    )
    return (
        f"Recommended: {action}. Predicted failure risk within the horizon drops from {before} to {after}, "
        f"{goal}. Cost {candidate.cost:.1f} units (illustrative).{route}"
    )
