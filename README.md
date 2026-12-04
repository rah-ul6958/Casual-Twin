# CausalTwin

**A causal digital twin for a CNC milling spindle: it finds why the machine is failing, which
lever actually prevents it, and how much to change it, and it checks its own answers. The same engine
also runs on a simulated cloud service.**

Hackathon track SNH-AI-01, "CausalTwin: AI That Discovers Why a System Is Failing".

- Live demo: https://casual-twin.vercel.app/ (free hosting: if the backend has been idle, the first load takes about a minute while it wakes up)
- Demo video: `[video link: add after recording]`

![CausalTwin Control Room: live sensors, the twin's failure-risk estimate and the simulator ground truth](docs/screenshots/02-control-room.png)

`[GIF placeholder: a 10-second loop of the guided demo]`

> **Everything shown is simulated.** The machine is a simulator we built; its physical constants are
> illustrative and plausible, not taken from a real machine datasheet. Because we built it, we know
> the true causes, which is what lets us check every claim below. Every number in this README is
> generated from result files produced by code (`backend/scripts/update_readme_results.py`).

## The problem: prediction is not understanding

Most predictive-maintenance AI answers "failure is likely". A maintenance engineer then has to guess
what to change. The usual guess comes from feature importance: whatever the model leans on most.

That guess can be badly wrong. In our spindle, **vibration rises before failures**: fast, heavily
loaded cutting with a worn tool vibrates more, and the same conditions overheat the bearing and wear
the tool, which are what actually cause failures. Vibration is a symptom. A standard model
(XGBoost + SHAP) ranks it as the top risk factor, so the standard advice is "damp the vibration",
which does nothing for the failure risk. This is the **Correlation Trap**.

Avoiding the obvious symptom is not enough. Even a careful predictive approach that tries every
possible change and asks the failure model which one lowers the risk is still asking "how risky is a
machine that looks like this?", not "what happens if I change this?". It holds the temperatures it
reads fixed while it moves a lever, so it misses benefits that flow through them, and it can say "no
action needed" or pick a change that makes things worse. The benchmark below measures this.

CausalTwin learns the cause-and-effect structure from the sensor history, simulates what each
possible change would do, and recommends the cheapest change that actually brings the risk down.

<!-- results:headline:start -->
- **93%** of 30 simulated high-risk cases brought to 10% true failure risk or less by CausalTwin, against **50%** for the strongest predictive baseline (XGBoost predict-then-optimize: the same candidate actions, scored by a failure predictor; no predictive baseline reached the target in more than 57%).
- That baseline said no action was needed in **8 of 30** cases whose true risk was 16% to 25%, and made the machine riskier than doing nothing in **3**; CausalTwin did neither in any case.
- **9 of 9** injected physical faults were detected and the causal graph rewired; median detection delay **3 steps (30 s of machine time)**.
<!-- results:headline:end -->

## What CausalTwin does

The six outputs required by the brief, where to see them, and where the code lives:

| Required output | In the app | Code |
|---|---|---|
| Working causal AI engine | Graph Explorer, System Console | `backend/causaltwin/engine/` (`discovery.py`, `causal_model.py`, `twin.py`) |
| Dynamic causal graph, continuously updated | Graph Explorer (live values, rewiring animation, version history) | `engine/`, `intelligence/drift.py`, `api/live.py` (`graph_update` messages) |
| What-if simulator | What-If Lab (`POST /whatif`) | `engine/whatif.py` |
| Intervention recommendation engine (smallest change that prevents failure) | Advisor (`GET /recommend`, `POST /apply`) | `intelligence/optimizer.py` |
| Confidence and explanation layer | Every page: "How was this computed?" drawers, confidence bars, root-cause paths, model cards | `engine/confidence.py`, `engine/root_cause.py`, `provenance` blocks in `api/schemas.py`, `frontend/src/components/transparency/` |
| Demonstration on a simulated dataset | Guided demo (top bar), Benchmark page; a second simulated domain, a cloud service (domain selector in the top bar) | `simulator/`, `api/live.py` (`DemoScript`), `intelligence/benchmark.py`, `domains.py`, `simulator/cloud.py` |

The app opens in **Simple view**: each page starts with one plain-language sentence about what it shows
(on the Control Room, what the live data means right now), and technical panels are folded behind
"Show details". **Expert view** (switch in the top bar or the sidebar) shows everything at once.

## Signature features

**1. The Correlation Trap benchmark.** Thirty high-risk moments are found in five scenarios. At each
one, CausalTwin's recommendation and three predictive baselines built on the same XGBoost failure
predictor are all applied to forks of the real simulator, from the same state with the same random
seeds. The main comparison is the strongest baseline, B3 (predict-then-optimize): CausalTwin's own
candidate actions, costs and target, with each candidate scored by XGBoost. B1 (the standard SHAP rule:
top feature mapped to an engineer's action) and B2 (top SHAP feature among the levers and tool wear) are
reported too. The simulator judges the outcome. Every case is reported, including the ones CausalTwin
loses, and every method is flagged where it made things worse than doing nothing or said "no action"
while the risk was high.

**2. Causal Drift Detection.** Machines change: a coolant filter clogs, a lubricant line leaks, a
bearing gets damaged. CausalTwin watches its own one-step prediction errors (CUSUM). When they drift,
it collects fresh data, re-runs causal discovery, shows which cause-effect links changed, rewires the
graph live, refits the affected equations, and marks earlier recommendations as outdated.

**3. Verified by intervention.** Every time an operator changes a setpoint, that is a real
intervention. CausalTwin treats the logged setpoint changes as natural experiments: it measures how
each variable moved in the steps after a clean change, against its trend before, and pools many
changes. A lever edge whose measured effect is significant with the sign the twin predicts gets a
"verified by intervention" badge in the Graph Explorer, with an event-study chart in the edge drawer.
This evidence does not depend on causal discovery at all. It also works on uploaded time series
whose lever columns change in steps.

**4. One-click incident report.** Every risk alert and confirmed drift alert in the Control Room has
Markdown and PDF links. The report holds what a maintenance team would file: the time and machine
state, the root-cause path, the symptoms, the recommendation with its "act within" deadline, the
alternatives considered, the confidence breakdown, how it was computed (method, data window,
parameters), the assumptions and, after an action, predicted versus observed: the predicted risk, the
simulator's ground truth with the action in place, and whether a failure actually happened in the
window. The first page says the data is simulated. (`backend/causaltwin/api/incident_report.py`,
`GET /incident-report?alert=<id>&format=md|pdf`.)

**5. One engine, two domains.** The domain selector in the top bar switches the viewer's own simulation
between the CNC spindle and a simulated cloud service (traffic, CPU, queue, latency, errors, outages;
cache and replica levers; log volume as the symptom). The causal engine and the optimizer are the same
code: a domain is a description of its variables, levers, costs and simulator
(`backend/causaltwin/domains.py`), and the structure is discovered from data. Results and the honest
story of the first attempt are in [A second domain](#a-second-domain-a-simulated-cloud-service).

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    SIM["Simulated CNC spindle<br/>simulator/"]
    CSV["Uploaded CSV<br/>Bring Your Own Data"]
  end
  SIM --> ING["Ingestion<br/>event alignment, quality checks"]
  CSV --> ING
  ING --> DISC["Causal discovery<br/>PCMCI + failure screen + bootstrap"]
  DISC --> MODEL["Causal model<br/>lagged equations + failure model"]
  MODEL --> WHATIF["What-if simulator<br/>Monte Carlo rollouts"]
  WHATIF --> OPT["Optimizer<br/>cheapest change below the risk target"]
  MODEL --> RC["Root cause and symptoms"]
  ING --> DRIFT["Drift detection<br/>CUSUM, then re-discovery"]
  DRIFT -->|rewire and refit| MODEL
  BASE["Baselines<br/>XGBoost: SHAP rules and<br/>predict-then-optimize"] --> API
  OPT --> API["FastAPI REST + WebSocket"]
  RC --> API
  WHATIF --> API
  DRIFT --> API
  API --> UI["Next.js command center<br/>8 pages + guided demo"]
```

## How it works, step by step

1. **Ingest.** Sensor readings (one row every 10 s) and the event log (failures, maintenance, tool
   changes, setpoint changes) are aligned and quality-checked: gaps, flat lines, ranges.
2. **Discover.** PCMCI (Runge et al., 2019, via `tigramite`) tests every candidate cause at lags of 1 to
   3 steps while conditioning on all other candidates, so links that only exist through a common
   cause drop out. Rare jumps that a variable's causes cannot explain (such as tool chipping) are left
   out of that variable's test, so they cannot hide its real causes. A logistic screen on the long
   failure history finds the direct causes of failure.
   A moving-block bootstrap (20 resamples) gives every link a confidence value.
3. **Fit.** Each variable gets a linear equation in its discovered causes; failure gets a logistic
   model. Accuracy is measured on held-out data and shown on model cards.
4. **Simulate.** A what-if forces chosen variables to new values (Pearl's do-operator) and rolls the
   equations forward 200 times with resampled noise, with and without the change, using the same noise
   for both. Each rollout also draws its own failure-model coefficients from their estimated uncertainty.
   The result is the change in failure risk with an interval.
5. **Recommend.** The optimizer scores about 870 candidate changes (single levers, lever pairs, a tool
   change) in one batched pass, keeps those predicted to reach the risk target with a safety margin,
   re-checks the best five with fresh noise, and recommends the cheapest. Costs are illustrative units.
6. **Explain.** Root-cause analysis follows causal paths to failure and ranks their contributions;
   correlated variables with no causal path are listed as symptoms. Every result carries its method,
   data window, parameters, timing and assumptions.
7. **Watch for drift.** CUSUM on the equations' prediction errors flags a change; after 600 new steps
   the graph is re-discovered, compared with the old one, and rewired.
8. **Verify.** Because the machine is simulated, every claim can be checked against ground truth: the
   true graph, true risk and real outcomes of interventions. Ground truth appears only in clearly
   labelled validation views; the twin never uses it.

## Results

All results are on the simulator, judged by simulator ground truth.

### Correlation Trap benchmark

<!-- results:benchmark:start -->
| Metric | CausalTwin | B3: predict-then-optimize | B2: actionable SHAP | B1: naive SHAP |
|---|---|---|---|---|
| Reached the 10% target (true risk) | **28 / 30 (93%)** | 15 / 30 (50%) | 17 / 30 (57%) | 1 / 30 (3%) |
| Mean true risk after the action | **3.8%** | 10.2% | 14.4% | 30.1% |
| Mean risk reduction | **26.7 points** | 20.2 points | 16.0 points | 0.3 points |
| Failure rate within 30 steps (simulated futures) | **0.0%** | 5.0% | 10.0% | 23.8% |
| Mean cost (illustrative units) | **6.6** | 4.5 | 5.7 | 2.5 |
| Made things worse than doing nothing | **0** | 3 | 6 | 1 |
| Said no action while the true risk was above the target | **0** | 8 | 0 | 6 |

B1 maps the top SHAP feature to an engineer's action (vibration becomes damping, ambient temperature means no action). B2 takes the top SHAP feature among the four levers and tool wear. B3, the main comparison, scores CausalTwin's own candidate actions (same grid, costs, target and planning margin) with the XGBoost model, which can only change a lever's value in its input row.

No action: mean true risk 30.4%. Head to head against B3: CausalTwin better in 14, tied in 13, worse in 3 case(s): 0, 7, 27; against B2: better in 13, tied in 12, worse in 5; against B1: better in 29, tied in 1, worse in 0.
CausalTwin missed the target in 2 case(s): case 28 (tool_wear, true risk after 13.4%), case 29 (tool_wear, true risk after 11.2%).
B3: predict-then-optimize made things worse than doing nothing in case(s) 9, 14, 16; said no action while the risk was high in case(s) 8, 10, 11, 13, 15, 19, 21, 29.
B2: actionable SHAP made things worse than doing nothing in case(s) 8, 11, 14, 18, 23, 24.
B1: naive SHAP made things worse than doing nothing in case(s) 11; said no action while the risk was high in case(s) 0, 7, 8, 19, 21, 28.

| Scenario | Cases | CausalTwin reached target | B3: predict-then-optimize reached target | B2: actionable SHAP reached target | B1: naive SHAP reached target |
|---|---|---|---|---|---|
| normal | 6 | 100% | 83% | 83% | 0% |
| overload | 6 | 100% | 17% | 33% | 0% |
| cooling_failure | 6 | 100% | 17% | 67% | 17% |
| heat_wave | 6 | 100% | 67% | 33% | 0% |
| tool_wear | 6 | 67% | 67% | 67% | 0% |

What B1: naive SHAP blamed (top SHAP feature): vibration 22, ambient_temp 6, lube_rate 1, tool_wear 1.

What B2: actionable SHAP blamed (top actionable SHAP feature): tool_wear 17, lube_rate 7, coolant_flow 4, spindle_speed 1, load_pct 1.

Calibration: the twin's predicted risk against the simulator's true risk in the same cases.

| Twin prediction | Cases | Mean predicted | Mean true | Mean absolute error | Truth inside the 90% interval | Truth below / above it | Correlation |
|---|---|---|---|---|---|---|---|
| Risk with no action | 30 | 30.8% | 30.4% | 4.0 points | 90% | 3 / 0 | 0.96 |
| Risk after its own action | 30 | 3.5% | 3.8% | 1.1 points | 43% | 16 / 1 | 0.97 |
| ... after a lever change | 11 | 7.7% | 9.4% | 1.8 points | 91% | 0 / 1 | 0.22 |
| ... after a tool change | 19 | 1.1% | 0.5% | 0.7 points | 16% | 16 / 0 | 0.91 |

Settings: 6 situations per scenario, 8 seeds each, 30-step horizon; benchmark run took 12 s.
<!-- results:benchmark:end -->

### Causal graph recovery (against the simulator's true graph)

<!-- results:graph:start -->
| Metric | With the failure edges | Between sensors and levers only |
|---|---|---|
| True edges | 15 | 13 |
| Edges found (correct) | 15 (15) | 13 (13) |
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| F1 | 1.00 | 1.00 |
| Lag accuracy (correct edges) | 1.00 | 1.00 |
| Structural Hamming distance | 0 | 0 |

Missed: none. Extra (false) edges: none.
Trap check: discovered failure causes bearing_temp, tool_wear; vibration is not a discovered cause (failure-screen p = 0.93) although its correlation with failure is +0.25; predicted risk change when vibration is halved: 0.000.
<!-- results:graph:end -->

### Intervention accuracy and equation fit

<!-- results:intervention:start -->
20 random lever changes, 8 seeds each, 30-step horizon, judged against the real simulator:

| Prediction | Result |
|---|---|
| Bearing temperature: direction of change correct | 18 / 19 |
| Bearing temperature: mean absolute error at the horizon end | 1.26 deg C (true changes average 2.93 deg C) |
| Failure risk: direction of change correct | 9 / 9 |
| Failure risk: mean absolute error | 0.57 points (true changes average 1.56 points) |

| Fitted equation | Held-out accuracy |
|---|---|
| motor_current (linear) | R2 0.926 |
| coolant_temp (linear) | R2 0.922 |
| bearing_temp (linear) | R2 0.993 |
| vibration (linear) | R2 0.987 |
| tool_wear (linear) | R2 0.999 |
| failure (logistic) | AUC 0.961 |
<!-- results:intervention:end -->

### Drift detection

<!-- results:drift:start -->
Each fault is injected at step 3,000 of an otherwise normal run (1 step = 10 s).

| Fault | Seed | Detected after | Graph rewired after | Status |
|---|---|---|---|---|
| coolant_filter_clog | 11 | 2 steps (20 s) | 602 steps | confirmed |
| coolant_filter_clog | 12 | 4 steps (40 s) | 604 steps | confirmed |
| coolant_filter_clog | 13 | 3 steps (30 s) | 603 steps | confirmed |
| lube_leak | 11 | 3 steps (30 s) | 603 steps | confirmed |
| lube_leak | 12 | 3 steps (30 s) | 603 steps | confirmed |
| lube_leak | 13 | 3 steps (30 s) | 603 steps | confirmed |
| bearing_damage | 11 | 3 steps (30 s) | 603 steps | confirmed |
| bearing_damage | 12 | 3 steps (30 s) | 1210 steps | confirmed |
| bearing_damage | 13 | 3 steps (30 s) | 603 steps | confirmed |

Fault-free runs: 60,000 steps, 5 suspected alarms, 0 wrongly confirmed structural changes. Rewiring waits for 600 post-change steps of data before re-discovery.
<!-- results:drift:end -->

### Timings against the performance budget

<!-- results:timings:start -->
| Operation | Median | Slowest run | Budget | Within budget |
|---|---|---|---|---|
| Simulate 20,000 steps | 279 ms | 309 ms | 2.00 s | yes |
| Causal discovery on one 3,000-step window | 746 ms | 750 ms | 3.00 s | yes |
| Fit the causal model | 70 ms | 70 ms | 1.00 s | yes |
| One what-if simulation (200 rollouts) | 7 ms | 8 ms | 200 ms | yes |
| Recommendation search | 138 ms | 197 ms | 1.00 s | yes |
| One what-if simulation, cloud service (200 rollouts) | 6 ms | 7 ms | 200 ms | yes |
| Recommendation search, cloud service | 31 ms | 71 ms | 1.00 s | yes |
| Cloud service check (graph recovery and smaller benchmark) | 4.51 s | 4.51 s | 60.00 s | yes |
| Baseline XGBoost training | 290 ms | 310 ms | 10.00 s | yes |
| Full benchmark (30 cases) | 13.58 s | 13.58 s | 60.00 s | yes |

Measured on Linux (16 logical CPUs, Python 3.11.18) by `scripts/measure_timings.py`. Laptop timings vary up to about 3x with CPU throttling.
<!-- results:timings:end -->

### Third-party data: the AI4I 2020 dataset

The AI4I 2020 Predictive Maintenance Dataset (UCI, CC BY 4.0) is synthetic data modelled on a real
milling machine, published with the exact rules behind each failure mode; those rules reproduce its
labels on every row, so they can judge recommendations. CausalTwin analysed it through the Bring Your
Own Data path (tabular mode, with the physics features the documentation describes), recommended the
smallest change for every failed row, and was compared with XGBoost + SHAP on the same rows.

<!-- results:ai4i:start -->
| Failed rows whose failure the action removes | CausalTwin, linear failure model | CausalTwin, spline failure model | CausalTwin, spline + pairwise products | XGBoost + SHAP |
|---|---|---|---|---|
| All scored rows | 123 / 330 (37%) | 184 / 330 (56%) | 179 / 330 (54%) | 213 / 330 (65%) |
| Heat dissipation failures (115 rows) | 0% | 21% | 17% | 22% |
| Power failures (95 rows) | 47% | 87% | 88% | 77% |
| Overstrain failures (98 rows) | 85% | 93% | 94% | 82% |
| Tool wear failures (46 rows) | 9% | 2% | 0% | 93% |
| Mean cost (illustrative) | 1.6 | 2.1 | 1.9 | 1.9 |

10,000 rows, 339 failures; 330 scored (9 failures without a preventable mode are not scored).
Discovered failure causes: power_w, temperature_difference_k, wear_torque. CausalTwin's linear failure model: `logit P(failure(t)) = - 0.6908*temperature_difference_k(t) + 0.0007106*power_w(t) + 0.0002344*wear_torque(t) - 2.77` (held-out AUC 0.814); held-out AUC of the spline failure model 0.909; spline + pairwise products 0.931. Baseline XGBoost held-out AUC 0.964; it blamed torque_nm 135, tool_wear_min 97, air_temp_k 61, speed_rpm 36, process_temp_k 1.
<!-- results:ai4i:end -->

What this shows, honestly: causal discovery found exactly the documented mechanism (failure caused by
the temperature difference, mechanical power and tool wear times torque, each built from the right
inputs). But these failure rules are thresholds: power must stay inside a window, and heat-dissipation
failures need a speed above a limit. A linear failure model only knows "less power is safer", so its
advice fails on low-power and heat-dissipation failures. The optional spline failure model uses the
same discovered causes but lets risk follow a curve in each cause: it learns the power window and
overtakes the tree-based baseline on power and overstrain failures (table above). Both lose clearly on
tool-wear failures: those depend on tool wear itself, and on speed for heat dissipation, while the
engine screens only sensors as direct failure causes, so wear and speed reach the failure model only
through wear x torque and power. On the simulator the spline model reaches the target equally often but
is worse calibrated, so the linear model stays the default there.

### A second domain: a simulated cloud service

The same engine, optimizer and UI also run on a simulated web service, switched per viewer with the
domain selector in the top bar. Its known causal chain is request rate -> CPU -> queue depth -> latency
-> error rate -> outage, with two levers (cache hit rate and replica count) and a symptom, log volume,
that rises with traffic and errors but causes nothing. Nothing in the engine or the optimizer was changed
for this domain: the structure is discovered from data. The smaller benchmark below compares CausalTwin
with B3 on high-risk moments in three stressed scenarios, judged by forks of the real simulator.

<!-- results:cloud:start -->
| 12 high-risk moments | CausalTwin | B3: predict-then-optimize |
|---|---|---|
| Reached the target (true risk <= 10%) | 9 / 12 | 3 / 12 |
| Mean true risk after the action | 10.3% | 15.2% |
| Mean cost (illustrative) | 11.1 | 5.9 |
| Worse than doing nothing | 0 | 1 |
| Did nothing while the true risk was above the target | 0 | 1 |

Head to head against B3: CausalTwin left the lower true risk in 10 cases, B3 in 0, 2 ties. CausalTwin missed the target in 3 cases; in 2 of them it predicted the miss itself (no evaluated option reached the target); in 1 (case 11, cache_degradation) it predicted success but a fault it had not seen made it wrong. The twin's 90% interval held the true risk after its action in 92% of cases.

Graph recovery on 60,000 training steps (172 outages): 9 of 9 true edges found, precision 1.00, lag accuracy 1.00. Discovered outage causes: error_rate; log_volume is listed as a symptom, not a cause (halving it changes the predicted risk by +0.0 points). Seeds: simulator constants checked on 3901 only, twin trained on 3101, cases from 9100 on. Only B3 runs here (B1 and B2 need a spindle-specific feature-to-action mapping). Produced by `scripts/run_cloud.py`.
<!-- results:cloud:end -->

The first attempt failed, and it is reported here. With the error rate almost a lagged copy of latency,
the engine could not tell the outage's direct cause from its mediators: on the training seed error_rate
had p = 0.014 against the 0.01 significance level, no outage cause was found, and the twin reached the
target in 0 of 12 cases against 5 of 12 for B3. The engine's settings were not changed for this domain.
On five separate tuning seeds the cause was found on 2 of 5; with twice the data on 4 of 5; with
independent sources for the error rate (as real services have: failing dependencies, bad releases) on
5 of 5. The last was kept, the twin retrained and the benchmark above run once. These first-attempt
numbers come from that run, not from the current result file. The guided demo is written for the
spindle and is only available there.

### Many simultaneous viewers

<!-- results:load:start -->
25 simulated viewers for 64 s, each like a browser tab with its own session id (live stream open, status polled every 3 s, occasional what-ifs and recommendations), against one backend process on the development laptop, allowing 4 private simulations:

| Request | Count | Median | 95th percentile | Outcomes |
|---|---|---|---|---|
| GET /metrics | 445 | 129 ms | 321 ms | 200: 445 |
| GET /recommend | 33 | 69 ms | 8.26 s | 200: 12, 503: 21 |
| POST /whatif | 33 | 93 ms | 631 ms | 200: 9, 503: 24 |

503 means "busy, retry": at most two heavy computations run at once by design. Live stream: 4.5 messages per viewer per second, 0 failed connections. 4 viewers got a private simulation, which ran at 1.79 to 1.95 steps per second; the other 21 shared one simulation, which ran at 1.6 steps per second (target 5 each): the simulations share the CPU with each other and with the heavy requests.
<!-- results:load:end -->

Refresh these tables after re-running the experiments:

```bash
cd backend
python scripts/run_validation.py          # graph recovery, intervention accuracy, model cards
python scripts/run_benchmark.py --drift   # benchmark, calibration and drift results
python scripts/run_ai4i.py                # the AI4I 2020 check
python scripts/measure_timings.py         # timings (stop the API server first)
python scripts/load_test.py               # load test (against a running server)
python scripts/update_readme_results.py   # rewrite the tables in README.md and docs/
```

## Limitations and assumptions

- **Simulated machine.** The spindle, its physics and its costs are illustrative. Nothing here has been
  validated on a real machine.
- **No hidden confounders.** PCMCI assumes every common cause of two measured variables is itself
  measured (causal sufficiency). An unmeasured common cause can create a false link.
- **Linear, lagged effects.** Equations are linear in their causes with lags of 1 to 3 steps; real
  machines have non-linear effects and thresholds. The AI4I check above shows the cost: where failures
  follow threshold rules, the linear failure model gives poor advice. An optional spline failure model
  (choose it when uploading data) handles windows and thresholds in each cause, but only sensors are
  screened as direct failure causes, so a failure driven by a lever itself (tool wear, speed) is still
  missed.
- **Stable structure within a window.** Discovery assumes the structure does not change inside the
  analysed window; drift detection handles changes between windows, with a 600-step delay to rewire.
- **What-if holds untouched levers constant.** If an operator changes them during the horizon, the
  prediction can be wrong; this was seen during development.
- **Intervals after a tool change are too narrow at the low end.** Every rollout draws its own failure-model
  and linear-equation coefficients, so the intervals include coefficient uncertainty. With no action
  they cover the truth about as often as stated. After a lever change they mostly do; after a tool
  change the twin predicts a small risk where the truth is smaller still, because a
  logistic failure model cannot go as low as the real hazard of a fresh tool. The benchmark's
  calibration table shows the coverage for each case and which side the misses fall on.
- **Risk estimates are calibrated on average but not everywhere.** Across the benchmark cases the mean
  predicted risk matches the true risk closely (calibration table), but in extreme states at the edge of
  the training data, such as the demo's hot afternoon, the twin's estimate can be well below the ground
  truth. The cause, measured: the failure model is estimated from about 90 failures; fits on other
  60,000-step histories over- or under-estimate the same state by tens of percent. A longer history was
  tried and is not used: it improved some results but worsened calibration and caused false drift
  confirmations.
- **Costs are illustrative units, not money**, and the benchmark covers this one simulator.

What changes for a real deployment: the ground-truth checks disappear (there is no simulator to compare
against), so recommendations become hypotheses to confirm with small, safe trial changes; the levers
must have varied in the history; enough failure events are needed (the failure model refuses to fit
with fewer than 15); and the assumptions above must be reviewed with the machine's engineers.

## Real-world use

**Bring Your Own Data (works today).** On the Data page, upload a CSV from any machine, mark each column
as a control lever, sensor, environment variable or failure outcome, and CausalTwin runs discovery and
fits the equations. It shows the discovered graph and model cards, and states clearly that no ground
truth exists for uploaded data. Limits: 20 MB, 50,000 rows, 40 columns.

**Connecting a real machine (built; tested against a stand-in agent, not a real machine).** The live
loop reads rows through one small interface (`backend/causaltwin/connectors/`), so the simulator can be
replaced by:

- **MTConnect** (`CAUSALTWIN_DATA_SOURCE=mtconnect`): the read-only HTTP/XML standard many CNC machines
  expose. The backend polls the agent's `/current` once per step (10 s) and maps data items to model
  variables with `CAUSALTWIN_TAG_MAP`. It is tested end to end against `scripts/fake_mtconnect_agent.py`,
  a stand-in agent that serves simulator values (a test tool; no real machine was available).
- **Log replay** (`CAUSALTWIN_DATA_SOURCE=replay`): streams a recorded CSV as if it were live.

With a non-simulator source the app says so everywhere (a "Live data" badge instead of "Simulated"),
there is no ground truth, fault injection, scenarios and the guided demo are switched off, and
recommendations are advisory: shown to an engineer, never written to the machine. Before using a real
machine, the twin must be trained on that machine's own history (Bring Your Own Data) and its tags
mapped; OPC UA, MQTT and historian connectors would follow the same interface.

**Who it is for.** Small and medium manufacturers that cannot afford trial-and-error experiments on
production machines: every change tried on a running machine risks a stop or scrap, so a change should
be tested on the twin first.

## Scalability

Measured today: one backend process serves many viewers (see "Many simultaneous viewers" above) and
the container runs within 512 MB (see "Putting it online").

**One simulation per viewer (built).** Each browser tab sends a random session id
(`frontend/src/lib/session.ts`), and the backend gives each id its own live simulation, guided demo,
live stream and console log (`backend/causaltwin/api/sessions.py`). One judge's Reset, fault injection or
demo therefore never changes what another judge sees. Watched simulations share the CPU of one
process: on the development laptop each ran at about 4.9 steps per second alone, 4.7 to 4.9 with two and
2.9 with four watched at once (target 5), and about 1.8 under the heavy 25-viewer load above. Their number is
therefore limited: `CAUSALTWIN_MAX_SESSIONS`, 4 by default and 2 on Render's free plan. A simulation
steps only while someone watches it; a private one is replaced when all slots are taken and nobody has
watched it for 30 seconds, and is deleted after 10 unwatched minutes. Viewers beyond the limit share one simulation, and the top bar
says "Shared" instead of "Private", with the reason. Scripts and health checks without a session id use
that shared simulation too. With a real machine (MTConnect) there is one machine, so all viewers share
its live view.

The demo still runs one twin of one machine; scaling to a factory would follow this design (not built
yet):

- **One twin per machine.** Each twin is small: its fitted model is a handful of linear equations plus a
  logistic model, and a risk estimate takes milliseconds. Many twins fit on one server.
- **Discovery only when needed.** Full causal discovery (the expensive step, a few seconds per window; see
  the timings table) runs at commissioning and after a drift alert, not continuously. Between alerts each twin only does
  cheap prediction and CUSUM checks.
- **Incremental fitting.** After drift, only the equations whose causes changed are refitted (already
  how rewiring works).
- **Horizontal scaling of the API.** The API is stateless apart from the live twin; twins would move to
  worker processes keyed by machine id, with a message bus carrying sensor data in and alerts out.
- **Shared knowledge.** Machines of the same model could start from a shared graph and adapt it, cutting
  the history each new machine needs.

## Running it

There are two ways to run CausalTwin on your own computer. **Docker is the easiest**: one command
starts everything, with nothing else to install. The second way runs the backend and the frontend
directly with Python and Node.js.

### Option 1: Docker (recommended)

**You need:**

- [Git](https://git-scm.com/downloads), to download the code.
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) on Windows or macOS (on Windows it
  uses WSL 2, which its installer sets up), or Docker Engine with the Compose plugin on Linux.
- About 5 GB of free disk space and 4 GB of RAM.

**Steps:**

1. **Start Docker Desktop** and wait until it says the engine is running.
2. **Download the code** and open the folder:

   ```bash
   git clone https://github.com/rah-ul6958/Casual-Twin.git
   cd Casual-Twin
   ```

3. **Build and start everything:**

   ```bash
   docker compose up --build
   ```

   The first time this takes several minutes: it downloads the base images, installs the Python and
   Node.js packages, and trains the models of both simulated domains inside the image. Later starts
   take a few seconds. The frontend waits until the backend reports healthy.
4. **Open http://localhost:3000** in your browser. The top bar shows a green **Live** indicator and a
   step counter that keeps increasing. The API and its interactive documentation are at
   http://localhost:8000/docs.
5. **To stop:** press `Ctrl+C` in the terminal, or run `docker compose down`. To start again later:
   `docker compose up` (add `--build` only after changing the code).

Settings are optional. To change them, copy `.env.example` to `.env` (Windows PowerShell:
`Copy-Item .env.example .env`; macOS and Linux: `cp .env.example .env`), edit it, and run
`docker compose up --build` again. The comments in the file explain each setting.

### Option 2: Without Docker

**You need:** Git, [Python 3.11](https://www.python.org/downloads/) (the version the project is tested
with) and [Node.js](https://nodejs.org/) 20.9 or newer. Use two terminals.

**Terminal 1, the backend:**

```bash
cd Casual-Twin/backend
python3.11 -m venv .venv               # Windows: py -3.11 -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt        # requirements-dev.txt adds the test tools
uvicorn causaltwin.api.app:app --port 8000
```

The first start trains the models and caches them in `backend/data/` (under a minute on a laptop);
later starts load them in seconds. Wait until the terminal shows `Application startup complete`.

**Terminal 2, the frontend:**

```bash
cd Casual-Twin/frontend
npm install
npm run dev                            # or, faster in the browser: npm run build, then npm run start
```

Open http://localhost:3000. The frontend looks for the backend at http://localhost:8000 by default, so
no settings are needed. (To point it elsewhere, copy `frontend/.env.example` to `frontend/.env.local`
and edit it.)

### What to try first

1. **Guided demo** (top bar): eight steps in which risk rises, CausalTwin recommends the cheapest fix,
   it is applied, a hidden fault appears and the causal graph rewires itself. Press **Next beat** to
   move on.
2. **Benchmark** page: CausalTwin against three predictive baselines on 30 simulated high-risk moments,
   every case listed, losses included.
3. **Domain selector** (top bar): switch from **CNC spindle** to **Cloud service** to see the same
   engine on a simulated web service. Switch back to play the guided demo.
4. **Ask the Twin** (top bar): ask "Why is risk rising?" and open "How I got this".
5. **Incident report:** after the guided demo, open the Control Room and click **PDF** on a risk alert.

Each browser tab gets its own simulation, so experimenting in one tab does not affect another.

### If something goes wrong

| Problem | Fix |
|---|---|
| `Cannot connect to the Docker daemon` or `failed to connect to the docker API` | Docker Desktop is not running. Start it and wait until it is ready. |
| `port is already allocated` (8000 or 3000) | Another program uses the port. Stop it, or set `BACKEND_PORT` / `FRONTEND_PORT` in `.env`; if you change the backend port, also set `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_WS_URL` to it, then `docker compose up --build`. |
| The page loads but the top bar says **Offline - retrying** | The backend is still starting (first start). Wait a minute; it connects by itself. |
| A panel says "The server is busy" | Several heavy computations are running; the browser retries by itself. If it stays, press **Retry**. |
| The **Guided demo** button is greyed out | The domain selector is on **Cloud service**. Switch it to **CNC spindle**. |
| Windows: `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, then activate again. |
| Windows: Git says `detected dubious ownership in repository` | Run `git config --global --add safe.directory <path to the folder>` once. |
| `pip install` fails on a newer Python | Use Python 3.11; some scientific packages are pinned to versions built for it. |

### Tests and checks

```bash
cd backend && pip install -r requirements-dev.txt
python -m pytest -q && python -m ruff check . && python -m mypy causaltwin scripts tests
cd ../frontend && npm run lint && npm run typecheck && npm run build   # typecheck generates Next.js route types first
npx playwright install chromium         # once: the browser for the end-to-end tests
npx playwright test --project=chromium  # end-to-end tests
```

The end-to-end tests use the backend on port 8000 and the built frontend on port 3000. On Windows,
with the backend's virtual environment in `backend/.venv`, Playwright starts both itself. Otherwise start
them first: the backend with the environment variable `CAUSALTWIN_MAX_SESSIONS=60` (every test opens its
own simulation), and the frontend with `npm run start` after `npm run build`.

### Putting it online (free plans)

The backend runs on [Render](https://render.com) (free plan, from `render.yaml`) and the website on
[Vercel](https://vercel.com) (free Hobby plan). Both build straight from the GitHub repository; no
secrets are needed. Do the steps in this order: the website needs the backend's address, and the
backend then needs the website's address. Button names on both sites may change a little over time.

**1. Backend on Render**

1. Sign up at https://render.com with GitHub.
2. Click **New +** then **Blueprint**, and pick this repository (if it is not listed, give Render access
   to it on GitHub). Render reads `render.yaml` and shows one service, `causaltwin-backend`, on the free
   plan.
3. When asked, enter `http://localhost:3000` for `CAUSALTWIN_CORS_ORIGINS` (it is replaced in part 3)
   and leave `CAUSALTWIN_CORS_ORIGIN_REGEX` empty. Click **Apply**.
4. Wait for the build (it installs everything and trains the models; several minutes). When the service
   shows **Live**, copy its address, for example `https://causaltwin-backend.onrender.com`.
5. Check it: open `https://YOUR-BACKEND/health`. It answers `"status":"ok"` (the first time can take
   about a minute).

**2. Website on Vercel**

1. Sign up at https://vercel.com with GitHub, click **Add New...** then **Project**, and import this
   repository.
2. Set **Root Directory** to `frontend` (click **Edit**). The framework is detected as Next.js.
3. Add two **Environment Variables** (no slash at the end):

   | Name | Value |
   |---|---|
   | `NEXT_PUBLIC_API_URL` | the backend address, for example `https://causaltwin-backend.onrender.com` |
   | `NEXT_PUBLIC_WS_URL` | the same address with `wss://` and `/ws/stream`, for example `wss://causaltwin-backend.onrender.com/ws/stream` |

4. Click **Deploy** and copy the website address, for example `https://causaltwin.vercel.app`.
   These values are built into the website: after changing them, use **Deployments > ... > Redeploy**.

**3. Let the backend accept the website**

In Render, open `causaltwin-backend`, then **Environment** in the left sidebar. Set
`CAUSALTWIN_CORS_ORIGINS` to the website address exactly (with `https://`, no slash at the end) and
click **Save Changes**. Render restarts the backend.

**4. Check it**

Open the website. The top bar turns green and says **Live**, and the step counter increases. Then try
the **Guided demo** (all 8 beats), the **Benchmark** page, the domain selector (**Cloud service** and
back), **Ask the Twin**, and, after the demo, the **PDF** link on a risk alert in the Control Room.
Finally, put the website address in the **Live demo** line at the top of this README.

**What to expect on the free plan**

The free backend has 0.1 CPU and 512 MB. Measured on a container of that size: it is ready about 70 s
after starting and uses about 235 MB with both domains loaded; a recommendation takes 3.5 to 8 s, the
whole guided demo about a minute. It is slower than a laptop, but everything works.

The free backend **sleeps after 15 minutes without visitors**, and the first visit afterwards waits about
a minute while it wakes. Meanwhile the top bar says **Connecting** or **Offline - retrying**; leave the
page open: it reconnects, and panels that could not load reload by themselves.

- **Before you present or record:** open `https://YOUR-BACKEND/health`, wait for `"status":"ok"`, then
  open the website and keep the tab open.
- **To keep it awake** (optional): a free uptime monitor, such as UptimeRobot or cron-job.org, can open
  `https://YOUR-BACKEND/health` every 10 minutes. One service running all month uses about 744 of
  Render's 750 free hours. Check Render's current terms before relying on this.
- **Faster for live judging** (optional): switch the Render service to a paid instance for the judging
  window only (**Settings > Instance Type**, then back to **Free** afterwards), or run everything on a
  laptop with `docker compose up` and share it with a free Cloudflare quick tunnel
  (`cloudflared tunnel --url http://localhost:3000` for the website and the same for port 8000, then set
  the `NEXT_PUBLIC_` and `CAUSALTWIN_CORS_ORIGINS` values in `.env` to the tunnel addresses and run
  `docker compose up --build`).
- **Two private simulations at a time** on the free plan (`CAUSALTWIN_MAX_SESSIONS=2` in `render.yaml`);
  more visitors share one, and the top bar says **Shared**.
- **Optional language model** for Ask the Twin: add `GROQ_API_KEY` and `CAUSALTWIN_ASSISTANT_MODEL` under
  **Environment** in Render. Without them it answers from fixed templates.

**If something goes wrong online**

| What you see | Fix |
|---|---|
| **Offline - retrying** for more than two minutes, while `/health` works | `NEXT_PUBLIC_WS_URL` is wrong (it needs `wss://` and `/ws/stream`), or the website was not redeployed after changing it. |
| "Cannot reach the CausalTwin backend" and a CORS error in the browser console | `CAUSALTWIN_CORS_ORIGINS` in Render does not exactly match the website address (check `https://` and that there is no slash at the end). |
| The Render build fails | Read the build log under **Logs** in Render; `docker build backend` must succeed locally too. |
| The service restarts with out-of-memory errors | Keep `CAUSALTWIN_DISCOVERY_JOBS=1` (set in `render.yaml`), or use a plan with more memory. |

## Sample data

- Sample data in `backend/data/samples/` is simulated by the spindle simulator (illustrative constants, no ground truth included); regenerate it with `python scripts/generate_samples.py`.

## Tech stack

- **Backend:** Python 3.11, NumPy, pandas, SciPy, scikit-learn, tigramite (PCMCI), statsmodels, XGBoost and
  SHAP (baseline only), FastAPI, Uvicorn, Pydantic, pytest.
- **Frontend:** Next.js (App Router) with TypeScript, Tailwind CSS, shadcn/ui, React Flow, Recharts, Zustand,
  Framer Motion, Playwright.
- **Deployment:** Docker, Render (backend with WebSockets), Vercel (frontend).

No GPU and no deep learning: every model trains in seconds on a laptop CPU.

## Credits and citations

- J. Runge, P. Nowack, M. Kretschmer, S. Flaxman, D. Sejdinovic (2019). Detecting and quantifying causal
  associations in large nonlinear time series datasets. *Science Advances* 5(11), eaau4996. (PCMCI)
- J. Runge (2020). Discovering contemporaneous and lagged causal relations in autocorrelated nonlinear
  time series datasets. *Proceedings of UAI 2020*. (PCMCI+, used for tabular uploads)
- `tigramite`, the reference implementation of PCMCI by Jakob Runge and contributors (GPL-3.0):
  https://github.com/jakobrunge/tigramite
- T. Chen, C. Guestrin (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
- S. M. Lundberg, S.-I. Lee (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS 2017*. (SHAP)
- S. M. Lundberg et al. (2020). From local explanations to global understanding with explainable AI for
  trees. *Nature Machine Intelligence* 2, 56-67. (TreeExplainer)
- E. S. Page (1954). Continuous inspection schemes. *Biometrika* 41(1/2), 100-115. (CUSUM)
- H. R. Künsch (1989). The jackknife and the bootstrap for general stationary observations.
  *Annals of Statistics* 17(3), 1217-1241. (moving-block bootstrap)
- S. Matzka (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications. *Third
  International Conference on Artificial Intelligence for Industries (AI4I)*, 91-95. The AI4I 2020
  Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0, DOI 10.24432/C5HS5C
  (included as `backend/data/external/ai4i2020.csv`; the only change: line endings converted to LF).

## License

GPL-3.0, to stay compatible with `tigramite`. See [LICENSE](LICENSE).
