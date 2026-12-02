"""One-click incident report (Phase 7, task C4): Markdown and PDF from a risk or confirmed drift alert.

The report rebuilds the twin's analysis as of the alert: the live buffer's rows up to the alert step
give the machine state, the root cause and the recommendation (computed now with the current twin; the
report says which graph version). It adds the alternatives the optimizer considered, the confidence
breakdown, provenance and assumptions, and, if a recommendation was applied after the alert, what was
predicted against what was observed. Simulated data is labelled as such on the first page; simulator
ground truth appears only as a labelled validation value.

The Markdown is the source; the PDF is rendered from it with fpdf2 (core fonts, so the text is kept to
Latin-1).
"""

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from fpdf import FPDF

from causaltwin.config import (
    MEASURED_VARIABLES,
    OPTIMIZER_TARGET_RISK,
    SECONDS_PER_STEP,
    WHATIF_HORIZON,
)
from causaltwin.intelligence.optimizer import recommend
from causaltwin.intelligence.schemas import Recommendation

ALTERNATIVES_SHOWN = 6
RECOMMENDATION_METHOD = (
    "Grid search over single levers (2% steps), lever pairs (5% steps) and a tool change, scored by the batched "
    "what-if engine (Monte Carlo rollouts of the fitted causal model); top 5 re-checked with independent noise"
)


class IncidentReportError(ValueError):
    """The alert cannot be reported (unknown id, or not a risk or confirmed drift alert)."""


def _percent(value: float | None, digits: int = 1) -> str:
    """0.347 -> "34.7%"."""
    return "-" if value is None else f"{100.0 * value:.{digits}f}%"


def _number(value: Any) -> str:
    """A readable number (4 significant digits), or "-"."""
    if isinstance(value, bool) or value is None:
        return "-" if value is None else str(value)
    if isinstance(value, int | float) and np.isfinite(value):
        return f"{value:,.4g}" if abs(value) < 1e6 else f"{value:,.0f}"
    return str(value)


def _minutes(steps: int) -> str:
    """Steps as minutes of machine time."""
    return f"{steps * SECONDS_PER_STEP / 60.0:g} minutes"


def reportable(alert: dict[str, Any]) -> bool:
    """Risk alerts and confirmed drift alerts can be exported."""
    return alert.get("kind") == "risk" or (alert.get("kind") == "drift" and alert.get("status") == "confirmed")


def _alert_step(alert: dict[str, Any]) -> int:
    """The step an alert refers to."""
    for key in ("step", "rediscovery_step", "detected_step"):
        if alert.get(key) is not None:
            return int(alert[key])
    return 0


@dataclass(frozen=True)
class _LiveView:
    """A copy of what the report reads from a live session, taken under its lock.

    The live loop keeps adding rows while a report is built, so the report works on this copy
    instead of the session's own lists (iterating those could fail mid-way).
    """

    alerts: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    risk_history: list[dict[str, Any]]
    applied: list[dict[str, Any]]
    graph_versions: list[dict[str, Any]]
    step_count: int


def _history_at(rows: list[dict[str, Any]], step: int) -> tuple[pd.DataFrame, bool]:
    """The buffered rows up to `step` (True), or the most recent rows if the step is no longer buffered."""
    upto = [row for row in rows if int(row.get("step", -1)) <= step]
    exact = bool(upto) and int(upto[-1].get("step", -1)) == step
    return pd.DataFrame(upto if exact else rows), exact


def _truth_at(risk_history: list[dict[str, Any]], step: int) -> float | None:
    """The simulator's ground-truth risk computed at or just before `step` (validation only)."""
    best = None
    for point in risk_history:
        if point.get("true_risk_step") is not None and point["true_risk_step"] <= step:
            best = point.get("true_risk_within_horizon")
    return best


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(cell.replace("|", "/") for cell in row) + " |" for row in rows
    ]


def _recommendation_section(recommendation: Recommendation) -> list[str]:
    """The recommendation in the brief's form, then its details."""
    lines = ["## Recommendation", "", f"**{recommendation.headline}**", ""]
    if recommendation.act_by is not None:
        lines += [recommendation.act_by.sentence, ""]
    lines += [recommendation.explanation, ""]
    details = [
        f"- Cost: {recommendation.cost:.1f} illustrative units",
        f"- Time to effect: {recommendation.time_to_effect_seconds:g} s"
        if recommendation.time_to_effect_seconds is not None
        else "- Time to effect: -",
    ]
    details += [f"- Side effect: {effect}" for effect in recommendation.side_effects]
    details += [f"- Causal path: {path}" for path in recommendation.causal_paths]
    lines += details + [""]
    lines += ["## Alternatives considered", ""]
    rows = [
        [
            str(candidate.rank),
            candidate.label,
            _percent(candidate.risk),
            f"{_percent(candidate.risk_lower)} - {_percent(candidate.risk_upper)}",
            f"{candidate.cost:.1f}",
            "yes" if candidate.meets_target else "no",
        ]
        for candidate in recommendation.candidates[:ALTERNATIVES_SHOWN]
    ]
    lines += _table(["Rank", "Option", "Predicted risk", "90% interval", "Cost", "Below target"], rows)
    lines += ["", f"{recommendation.n_candidates} options were evaluated in total."]
    if recommendation.minimum_effective_change is not None:
        change = recommendation.minimum_effective_change
        lines.append(
            f"Minimum effective change (one lever): {change.change.lever} {change.change.change_pct:+.0f}%, "
            f"predicted risk {_percent(change.risk.probability)}."
        )
    if recommendation.least_effective_lever is not None:
        lines.append(f"Lever with the least effect: {recommendation.least_effective_lever.reason}")
    confidence = recommendation.confidence
    lines += ["", "## Confidence", ""]
    lines += _table(
        ["Component", "Value (0 to 1)"],
        [
            ["Causal path edges (bootstrap)", _number(confidence.path_edge_confidence)],
            ["Predicted risk interval", _number(confidence.interval_score)],
            ["Held-out accuracy of the equations", _number(confidence.validation_score)],
            ["Combined (geometric mean)", _number(confidence.combined)],
        ],
    )
    lines += ["", confidence.explanation, ""]
    return lines


def _drift_section(alert: dict[str, Any]) -> list[str]:
    """What changed in the machine's causal structure."""
    timeline = (
        f"First suspected at step {alert.get('detected_step')} "
        f"(change point near step {alert.get('change_point_step')})."
    )
    if alert.get("rediscovery_step") is not None:
        timeline += (
            f" Confirmed at step {alert.get('rediscovery_step')}, after rediscovering the structure "
            f"on the {alert.get('window_steps')} most recent steps."
        )
    lines = [
        "## Causal drift",
        "",
        f"Status: {alert.get('status')}. Equation that drifted: {alert.get('equation')}. {timeline}",
        "",
    ]
    changes = alert.get("edge_changes") or []
    if changes:
        lines += _table(
            ["Cause", "Effect", "Change", "Old coefficient", "New coefficient"],
            [
                [
                    change.get("cause", ""),
                    change.get("effect", ""),
                    change.get("change", ""),
                    _number(change.get("old_coefficient")),
                    _number(change.get("new_coefficient")),
                ]
                for change in changes
            ],
        )
        lines.append("")
    lines += [f"- {text}" for text in alert.get("explanation") or []]
    lines += [f"- Outdated advice: {text}" for text in alert.get("invalidated_recommendations") or []]
    return lines + [""]


def _after_action_section(view: _LiveView, alert_step: int, has_simulator: bool) -> list[str]:
    """Predicted versus observed for the first recommendation applied after the alert."""
    lines = ["## After the action: predicted versus observed", ""]
    applied = next((record for record in view.applied if int(record.get("step", -1)) >= alert_step), None)
    if applied is None:
        return lines + ["No recommendation has been applied since this alert.", ""]
    predicted = applied.get("predicted_risk_after") or {}
    horizon = int(applied.get("horizon_steps") or WHATIF_HORIZON)
    step = int(applied["step"])
    changes = ", ".join(f"{c['lever']} {c['change_pct']:+.0f}%" for c in applied.get("changes", []))
    action = ", ".join(part for part in (changes, "tool change" if applied.get("tool_change") else "") if part)
    lines.append(f"Applied at step {step}: {action or 'no change'}.")
    lines.append(
        f"Predicted failure risk within {_minutes(horizon)} when applied: {_percent(predicted.get('probability'))} "
        f"(90% interval {_percent(predicted.get('lower'))} - {_percent(predicted.get('upper'))})."
    )
    truth = applied.get("true_risk_after")
    if has_simulator and truth is not None:
        lower, upper = predicted.get("lower"), predicted.get("upper")
        where = ""
        if lower is not None and upper is not None:
            where = ", inside" if lower <= truth <= upper else ", outside"
            where += " the predicted 90% interval"
        lines.append(
            f"Simulator ground truth for a failure within {_minutes(horizon)} with the action in place "
            f"(validation only; not used by the twin): {_percent(truth)}{where}."
        )
    rows = [row for row in view.rows if step < int(row["step"]) <= step + horizon]
    if not rows:
        return lines + ["Nothing has been observed since the action yet.", ""]
    last_step = int(rows[-1]["step"])
    elapsed = last_step - step
    window = "the end of the prediction window" if elapsed >= horizon else f"{elapsed} of {horizon} steps so far"
    failure_steps = [int(row["step"]) for row in rows if row.get("failure")]
    if failure_steps:
        observed = f"{len(failure_steps)} failure(s), at step {', '.join(str(s) for s in failure_steps)}"
    else:
        observed = "no failure"
    lines.append(f"Observed from step {step} to step {last_step} ({window}): {observed}.")
    estimates = [point for point in view.risk_history if step < int(point["step"]) <= last_step]
    if estimates:
        twin = (estimates[-1].get("twin_risk") or {}).get("probability")
        lines.append(
            f"The twin's risk estimate at step {estimates[-1]['step']}, for the following {_minutes(horizon)}: "
            f"{_percent(twin)}."
        )
    lines.append(
        "One window is a single yes-or-no outcome, so on its own it cannot confirm or refute a predicted "
        "probability; the twin's calibration over many windows is in the validation results."
    )
    return lines + [""]


def build_incident_report(live: Any, alert_id: int) -> tuple[str, str]:
    """The report for one alert of this session, as (file stem, Markdown)."""
    with live.lock:  # one consistent copy of the session; the live loop keeps running meanwhile
        view = _LiveView(
            alerts=list(live.alerts),
            rows=list(live.buffer.rows),
            risk_history=list(live.risk_history),
            applied=list(live.applied),
            graph_versions=list(live.graph_versions),
            step_count=int(live.step_count),
        )
        engine, _ = live.snapshot()
        domain = live.domain
    alerts = view.alerts
    if not 0 <= alert_id < len(alerts):
        raise IncidentReportError(f"No alert {alert_id} in this run; there are {len(alerts)}.")
    alert = alerts[alert_id]
    if not reportable(alert):
        raise IncidentReportError("Incident reports are available for risk alerts and confirmed drift alerts.")
    from causaltwin.api.live import _timestamp

    step = _alert_step(alert)
    model = engine._require_fitted()
    history, exact = _history_at(view.rows, step)
    has_simulator = live.simulator is not None
    kind = "Risk" if alert.get("kind") == "risk" else "Causal drift"
    title = f"Incident report: {kind.lower()} alert at step {step}"
    lines = [f"# {title}", ""]
    if has_simulator:
        lines += [
            f"> SIMULATED DATA. This report is about CausalTwin's {domain.subject}. All "
            "values, costs and recommendations come from the simulation and are illustrative.",
            "",
        ]
    else:
        lines += [f"> Live data from {live.source_info.description}. Recommendations are advisory.", ""]
    message = alert.get("message") or " ".join(alert.get("explanation") or [])
    lines += [
        f"- Alert: {message}",
        f"- Time of the alert: {_timestamp(step)} (step {step}; one step = {SECONDS_PER_STEP:g} s)",
        f"- Report generated at step {view.step_count} ({_timestamp(view.step_count)})",
        f"- Causal graph used: version {len(view.graph_versions)} ({view.graph_versions[-1].get('reason', '')})",
    ]
    if not exact:
        lines.append(
            "- The alert step is no longer in the live buffer, so the analysis below uses the most recent state."
        )
    alert_risk = alert.get("risk") or {}
    if alert_risk.get("probability") is not None:
        lines.append(f"- Predicted risk when the alert fired: {_percent(alert_risk['probability'])}")
    version_then = max(
        (int(version.get("version", 1)) for version in view.graph_versions if int(version.get("step", 0)) <= step),
        default=1,
    )
    if version_then != len(view.graph_versions):
        lines.append(
            f"- The causal graph has changed since the alert (version {version_then} then, version "
            f"{len(view.graph_versions)} now). The analysis below applies today's twin to the state at the alert, "
            "so its numbers can differ from those at the time."
        )
    lines += ["", f"## {'Machine' if domain.name == 'cnc' else 'Service'} state at the alert", ""]
    latest = history.iloc[-1] if len(history) else pd.Series(dtype=float)
    lines += _table(
        ["Variable", "Value", "Unit"],
        [
            [name, _number(latest.get(name)), str(domain.variable_info.get(name, {}).get("unit") or "")]
            for name in (domain.measured_variables if has_simulator else MEASURED_VARIABLES)
            if name in latest
        ],
    )
    values = history[model.variables].tail(max(model.max_lag, 1) + 1)
    risk = engine.what_if([], history=values).baseline_risk if model.failure is not None else None
    lines += [
        "",
        f"The twin's predicted failure risk within {_minutes(WHATIF_HORIZON)}: "
        + (
            f"{_percent(risk.probability)} (90% interval {_percent(risk.lower)} - {_percent(risk.upper)})."
            if risk
            else "-"
        ),
        f"Target: {_percent(OPTIMIZER_TARGET_RISK, 0)}.",
    ]
    truth = _truth_at(view.risk_history, step) if has_simulator else None
    if truth is not None:
        lines.append(f"Simulator ground truth (validation only; not used by the twin): {_percent(truth)}.")
    root = engine.root_cause(values)
    lines += ["", "## Root cause", ""]
    if root.paths:
        lines += [
            f"{rank}. {path.description} ({_percent(path.share, 0)} of the explained risk)"
            for rank, path in enumerate(root.paths, start=1)
        ]
    else:
        lines.append("No risk-increasing causal path stands out.")
    lines += ["", "## Symptoms (move with failure, but do not cause it)", ""]
    lines += [
        f"- {symptom.variable} (correlation with failure soon {symptom.correlation:+.2f}): {symptom.explanation}"
        for symptom in root.symptoms
    ] or ["- None"]
    lines.append("")
    if alert.get("kind") == "drift":
        lines += _drift_section(alert)
    recommendation = None
    if model.failure is not None:
        recommendation = recommend(engine, values.to_numpy(dtype=float), domain=domain)
        lines += _recommendation_section(recommendation)
    lines += _after_action_section(view, step, has_simulator)
    lines += [
        "## How this was computed",
        "",
        "- Causal discovery: PCMCI (tigramite) with a joint test over each cause's lags, failure causes by "
        "multivariate logistic regression, edge confidence by moving-block bootstrap.",
        f"- Data window: the live buffer up to step {int(latest.get('step', step)) if len(history) else step}; "
        f"model fitted on {engine.window.n_rows if engine.window is not None else '-'} rows.",
        f"- Risk: {engine.settings.whatif_rollouts} Monte Carlo rollouts of the fitted causal model over "
        f"{_minutes(WHATIF_HORIZON)}.",
    ]
    if recommendation is not None:
        lines.append(
            f"- Recommendation: {RECOMMENDATION_METHOD}; {recommendation.n_candidates} options, selection rule "
            f"{recommendation.selection_rule}, search {recommendation.search_ms:.0f} ms."
        )
    lines.append(
        f"- Root cause: steady-state gains of the fitted equations along causal paths ({root.computation_ms:.1f} ms)."
    )
    lines += ["", "## Assumptions", ""]
    lines += [f"- {assumption}" for assumption in engine.get_assumptions()]
    lines += [
        "- Costs are illustrative units, not money.",
        "",
        "Generated by CausalTwin. Every number above was computed by the twin; simulator ground truth is shown only "
        "as labelled validation.",
        "",
    ]
    return f"causaltwin-incident-step-{step}", "\n".join(lines)


def _latin1(text: str) -> str:
    """Core PDF fonts are Latin-1: replace anything else."""
    return text.encode("latin-1", "replace").decode("latin-1")


def _plain(text: str) -> str:
    """Markdown emphasis and code marks removed."""
    return _latin1(re.sub(r"\*\*|`", "", text))


def markdown_to_pdf(markdown: str) -> bytes:
    """Render the report's Markdown (headings, quotes, lists, tables, paragraphs) as a PDF."""
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("|"):
            block = []
            while index < len(lines) and lines[index].startswith("|"):
                if not re.match(r"^\|(---\|)+$", lines[index]):
                    block.append([_plain(cell.strip()) for cell in lines[index].strip("|").split("|")])
                index += 1
            pdf.set_font("Helvetica", size=8)
            with pdf.table(text_align="LEFT", line_height=4.5, first_row_as_headings=True) as table:
                for cells in block:
                    row = table.row()
                    for cell in cells:
                        row.cell(cell)
            pdf.ln(2)
            continue
        if line.startswith("# "):
            pdf.set_font("Helvetica", style="B", size=15)
            pdf.multi_cell(0, 7, _plain(line[2:]), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", style="B", size=12)
            pdf.multi_cell(0, 6, _plain(line[3:]), new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("> "):
            pdf.set_font("Helvetica", style="B", size=10)
            pdf.set_fill_color(255, 243, 205)
            pdf.multi_cell(0, 5, _plain(line[2:]), fill=True, new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("**") and line.endswith("**"):
            pdf.set_font("Helvetica", style="B", size=10)
            pdf.multi_cell(0, 5, _plain(line), new_x="LMARGIN", new_y="NEXT")
        elif line.strip() == "":
            pdf.ln(1.5)
        else:
            pdf.set_font("Helvetica", size=9)
            pdf.multi_cell(0, 4.6, _plain(line), new_x="LMARGIN", new_y="NEXT")
        index += 1
    return bytes(pdf.output())
