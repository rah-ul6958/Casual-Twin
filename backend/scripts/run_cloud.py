"""Run the second-domain check (the simulated cloud service) and write data/cloud_results.json.

    python scripts/run_cloud.py

Trains (or loads) the cloud twin, compares its discovered graph with the simulator's true graph, checks
that log volume is a symptom and not a cause, and runs the smaller benchmark (CausalTwin against B3,
predict-then-optimize, judged by the real simulator). See causaltwin/intelligence/cloud_twin.py.
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causaltwin.config import CLOUD_RESULTS_PATH, MAIN_BASELINE  # noqa: E402
from causaltwin.intelligence.cloud_twin import run_cloud_check, train_cloud_models  # noqa: E402


def main() -> None:
    """Run, print a summary, and save the results."""
    warnings.filterwarnings("ignore")
    models = train_cloud_models()
    results = run_cloud_check(models, CLOUD_RESULTS_PATH)
    recovery = results["graph_recovery"]["with_failure"]
    print(
        f"Training: {results['training']['rows']} rows, {results['training']['outages']} outages. "
        f"Graph recovery: precision {recovery['precision']:.2f}, recall {recovery['recall']:.2f}, "
        f"lag accuracy {recovery['lag_accuracy']:.2f}; "
        f"extra {recovery['extra_edges']}, missed {recovery['missed_edges']}"
    )
    symptom = results["symptom_check"]
    print(
        f"Symptom check ({symptom['symptom']}): passed {symptom['passed']}; discovered outage causes "
        f"{symptom['discovered_failure_causes']}"
    )
    summary = results["summary"]
    for method in ("causaltwin", MAIN_BASELINE):
        if summary[method]:
            print(
                f"  {method:15s} success {summary[method]['n_success']}/{results['n_cases']}, "
                f"mean true risk after {summary[method]['mean_true_risk_after']:.1%}"
            )
    print(f"Wins: {summary['wins']}; {results['timing_seconds']['total']:.1f} s -> {CLOUD_RESULTS_PATH}")


if __name__ == "__main__":
    main()
