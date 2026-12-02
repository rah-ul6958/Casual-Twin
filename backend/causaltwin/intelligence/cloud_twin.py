"""The second domain end to end (Phase 7, task C5): the cloud service twin, its graph recovery and a
smaller benchmark.

Nothing in the engine, the optimizer or the baseline was changed for this domain. The engine is fitted
on the cloud simulator's data with the column roles of CLOUD_DOMAIN and discovers the structure itself;
the optimizer and the main baseline (B3, predict-then-optimize) search the domain's two levers with the
same grid, target, planning margin and selection rule as on the spindle. Results go to
data/cloud_results.json.

Seed discipline: the simulator's constants were checked only on CLOUD_TUNING_SEED (enough outages for a
powered failure model, and high-risk moments in every stressed scenario); the twin is trained on
CLOUD_TRAINING_SEED; the benchmark situations come from runs seeded from CLOUD_BENCHMARK_SEED_BASE.
"""

import hashlib
import json
import pickle
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from causaltwin.config import (
    BACKEND_DIR,
    BENCHMARK_MIN_TRUE_RISK,
    BENCHMARK_SEEDS_PER_SITUATION,
    CLOUD_BENCHMARK_MAX_STEPS_PER_RUN,
    CLOUD_BENCHMARK_SCENARIOS,
    CLOUD_BENCHMARK_SEED_BASE,
    CLOUD_BENCHMARK_SITUATIONS_PER_SCENARIO,
    CLOUD_MODEL_CACHE_PATH,
    CLOUD_RESULTS_PATH,
    CLOUD_TRAINING_CHUNK_STEPS,
    CLOUD_TRAINING_CYCLE,
    CLOUD_TRAINING_SEED,
    CLOUD_TRAINING_STEPS,
    CLOUD_TUNING_SEED,
    MAIN_BASELINE,
    OPTIMIZER_SELECTION_RULE,
    OPTIMIZER_TARGET_RISK,
    WHATIF_HORIZON,
)
from causaltwin.domains import CLOUD_DOMAIN
from causaltwin.engine.schemas import Intervention
from causaltwin.engine.twin import CausalTwinEngine
from causaltwin.engine.validation import graph_recovery_metrics
from causaltwin.ingestion import align_events
from causaltwin.intelligence.baseline import BaselineModel
from causaltwin.intelligence.benchmark import _summary, calibration_summary, evaluate_situation, find_situations
from causaltwin.intelligence.training import TrainedModels, code_fingerprint
from causaltwin.simulator.cloud import CLOUD_TRUE_EDGES, run_cloud_scenario_cycle
from causaltwin.utils.activity_log import get_activity_logger
from causaltwin.utils.timing import timed_step

SYMPTOM_TEST_PCT = -50.0  # the symptom check halves log volume and looks at the predicted risk


def cloud_fingerprint() -> str:
    """Hash of every source file that affects the cloud models (the spindle's sources plus the domains)."""
    digest = hashlib.sha256(code_fingerprint().encode())
    digest.update((BACKEND_DIR / "causaltwin" / "domains.py").read_bytes())
    return digest.hexdigest()[:16]


def train_cloud_models(use_cache: bool = True, cache_path: Path = CLOUD_MODEL_CACHE_PATH) -> TrainedModels:
    """Load the cloud twin and its baseline from the cache, or train and cache them."""
    fingerprint = cloud_fingerprint()
    if use_cache and cache_path.exists():
        try:
            with cache_path.open("rb") as handle:
                cached: TrainedModels = pickle.load(handle)
        except (EOFError, pickle.UnpicklingError, AttributeError, ImportError):
            cached = None  # type: ignore[assignment]  # an unreadable cache is retrained below
        if cached is not None and cached.fingerprint == fingerprint:
            cached.engine.logger = get_activity_logger()
            return cached
    warnings.filterwarnings("ignore")
    with timed_step("train_cloud_models", "Trained the cloud service twin and baseline") as timer:
        start_time = time.perf_counter()
        simulation = run_cloud_scenario_cycle(
            CLOUD_TRAINING_CYCLE, CLOUD_TRAINING_CHUNK_STEPS, CLOUD_TRAINING_STEPS, CLOUD_TRAINING_SEED
        )
        training_data = align_events(simulation.sensors, simulation.events)
        engine = CausalTwinEngine()
        engine.warm_up()
        engine.fit(training_data, CLOUD_DOMAIN.roles())
        baseline = BaselineModel(CLOUD_DOMAIN).fit(training_data)
        elapsed = time.perf_counter() - start_time
        outages = int(training_data["failure"].sum())
        timer.details.update({"rows": len(training_data), "outages": outages})
    models = TrainedModels(
        engine=engine,
        baseline=baseline,
        training_data=training_data,
        fingerprint=fingerprint,
        training_seconds=elapsed,
        details={"failures": outages, "rows": len(training_data), "domain": CLOUD_DOMAIN.name},
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    partial = cache_path.with_suffix(".tmp")  # written first, so a failed write never leaves a broken cache
    with partial.open("wb") as handle:
        pickle.dump(models, handle)
    partial.replace(cache_path)
    return models


def symptom_check(engine: CausalTwinEngine) -> dict[str, Any]:
    """log_volume must not cause outages in the discovered graph, and must be a listed symptom."""
    symptom = CLOUD_DOMAIN.symptom
    graph = engine.get_graph()
    failure_causes = sorted(edge.cause for edge in graph.parents_of("failure"))
    symptom_names = [item.variable for item in engine.get_symptoms()]
    halved = engine.what_if([Intervention(variable=symptom, change_type="percent", value=SYMPTOM_TEST_PCT)])
    return {
        "symptom": symptom,
        "discovered_failure_causes": failure_causes,
        "symptom_is_discovered_cause": symptom in failure_causes,
        "symptom_failure_correlation": engine.failure_correlations.get(symptom),
        "symptoms": symptom_names,
        "symptom_is_listed": symptom in symptom_names,
        "predicted_risk_change_when_symptom_halved": halved.risk_change,
        "passed": symptom not in failure_causes and symptom in symptom_names,
    }


def run_cloud_check(
    models: TrainedModels | None = None, output_path: Path | None = CLOUD_RESULTS_PATH
) -> dict[str, Any]:
    """Graph recovery and the smaller benchmark on the cloud service; every case is reported."""
    with timed_step("cloud_check", "Ran the cloud service check") as timer:
        start_time = time.perf_counter()
        models = models or train_cloud_models()
        engine = models.engine
        edges = engine.get_graph().edges
        recovery = {
            "with_failure": graph_recovery_metrics(edges, True, CLOUD_TRUE_EDGES),
            "without_failure": graph_recovery_metrics(edges, False, CLOUD_TRUE_EDGES),
        }
        seeds = [CLOUD_BENCHMARK_SEED_BASE + 1000 + k for k in range(BENCHMARK_SEEDS_PER_SITUATION)]
        situations = find_situations(
            CLOUD_BENCHMARK_SITUATIONS_PER_SCENARIO,
            CLOUD_BENCHMARK_SEED_BASE,
            seeds,
            WHATIF_HORIZON,
            domain=CLOUD_DOMAIN,
            scenarios=CLOUD_BENCHMARK_SCENARIOS,
            max_steps=CLOUD_BENCHMARK_MAX_STEPS_PER_RUN,
        )
        search_seconds = time.perf_counter() - start_time
        cases = [
            evaluate_situation(case_id, situation, models, seeds, WHATIF_HORIZON, domain=CLOUD_DOMAIN)
            for case_id, situation in enumerate(situations)
        ]
        results: dict[str, Any] = {
            "source": "Cloud simulator ground truth (benchmark judged by the real simulator)",
            "domain": CLOUD_DOMAIN.name,
            "settings": {
                "training_seed": CLOUD_TRAINING_SEED,
                "tuning_seed": CLOUD_TUNING_SEED,
                "benchmark_seed_base": CLOUD_BENCHMARK_SEED_BASE,
                "scenarios": list(CLOUD_BENCHMARK_SCENARIOS),
                "situations_per_scenario": CLOUD_BENCHMARK_SITUATIONS_PER_SCENARIO,
                "seeds_per_situation": len(seeds),
                "horizon_steps": WHATIF_HORIZON,
                "target_risk": OPTIMIZER_TARGET_RISK,
                "selection_rule": OPTIMIZER_SELECTION_RULE,
                "min_true_risk": BENCHMARK_MIN_TRUE_RISK,
                "baselines": [MAIN_BASELINE],
                "success": "true risk after the action <= target",
            },
            "training": {"rows": len(models.training_data), "outages": models.details.get("failures")},
            "graph_recovery": recovery,
            "symptom_check": symptom_check(engine),
            "n_cases": len(cases),
            "summary": {
                "causaltwin": _summary(cases, "causaltwin") if cases else {},
                MAIN_BASELINE: _summary(cases, MAIN_BASELINE) if cases else {},
                "mean_true_risk_no_action": float(np.mean([c.true_risk_no_action for c in cases])) if cases else None,
                "wins": dict(Counter(case.winner for case in cases)),
                "cases_where_causaltwin_is_worse": [c.case_id for c in cases if c.winner == "baseline"],
            },
            "per_scenario": {
                scenario: {
                    "n": len([c for c in cases if c.scenario == scenario]),
                    "causaltwin_success": _share([c.causaltwin.success for c in cases if c.scenario == scenario]),
                    "baseline_success": _share(
                        [c.baselines[MAIN_BASELINE].success for c in cases if c.scenario == scenario]
                    ),
                }
                for scenario in CLOUD_BENCHMARK_SCENARIOS
            },
            "cases": [case.model_dump() for case in cases],
            "calibration": calibration_summary(cases) if cases else {},
            "baseline_accuracy": models.baseline.metrics,
            "timing_seconds": {"situation_search": search_seconds, "total": time.perf_counter() - start_time},
        }
        timer.details.update({"cases": len(cases), "seconds": round(time.perf_counter() - start_time, 1)})
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _share(values: list[bool]) -> float | None:
    """The share of True values (None for an empty list)."""
    return float(np.mean(values)) if values else None
