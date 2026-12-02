# Final audit against the judging criteria

For each criterion: what proves it (features, screens, numbers) and what is still missing. Numbers
come from the generated block below, which is regenerated from the result files.

<!-- results:headline:start -->
- **93%** of 30 simulated high-risk cases brought to 10% true failure risk or less by CausalTwin, against **50%** for the strongest predictive baseline (XGBoost predict-then-optimize: the same candidate actions, scored by a failure predictor; no predictive baseline reached the target in more than 57%).
- That baseline said no action was needed in **8 of 30** cases whose true risk was 16% to 25%, and made the machine riskier than doing nothing in **3**; CausalTwin did neither in any case.
- **9 of 9** injected physical faults were detected and the causal graph rewired; median detection delay **3 steps (30 s of machine time)**.
<!-- results:headline:end -->

## Required outputs from the brief

| Required output | Present | Where to demonstrate it | Evidence |
|---|---|---|---|
| Working causal AI engine | Yes | Graph Explorer, System Console | Graph recovery against the true graph (README, "Causal graph recovery") |
| Dynamic causal graph (continuously updated) | Yes | Graph Explorer: live values on nodes, drift rewiring animation, version history; guided demo beat 7 | Drift table: every injected fault detected and the graph rewired |
| What-if simulator | Yes | What-If Lab (sliders, ripple through the graph, before/after forecasts) | Intervention accuracy table (direction and size of change against the real simulator) |
| Intervention recommendation engine (smallest intervention) | Yes | Advisor: cheapest change that meets the target, every evaluated option in a sortable table | Correlation Trap benchmark |
| Confidence / explanation layer | Yes | "How was this computed?" drawers, confidence bars and breakdowns, root-cause paths, symptoms list, model cards, activity log | Confidence computed from bootstrap, rollouts and held-out accuracy |
| Demonstration on a simulated dataset | Yes | Guided demo (8 beats, fixed seed), Benchmark page, sample CSVs in `backend/data/samples/`; a second simulated domain (a cloud service) from the top bar's domain selector | Demo plays end to end from the UI; five runs in a row were identical; the cloud results are below |

## Technical Implementation (25%)

- **Engine:**
  - PCMCI with full-condition MCI and a joint lag test, plus a logistic failure screen and moving-block
    bootstrap confidence.
  - Linear causal equations, batched Monte Carlo what-if, and a cost-aware optimizer with an independent
    re-check.
  - CUSUM drift detection with re-discovery and partial refits.
  - The same engine and optimizer run unchanged on a second simulated domain, a cloud service: a domain
    is a description of its variables, levers, costs and simulator (`backend/causaltwin/domains.py`), and
    the engine discovers the structure from data in both.
  - One-click incident report from any risk or confirmed drift alert, as Markdown or PDF
    (`backend/causaltwin/api/incident_report.py`).
- **System:**
  - FastAPI with typed Pydantic schemas and a provenance block on every result, plus a WebSocket stream.
  - Next.js frontend, strict TypeScript.
- **Quality:**
  - 139 backend tests: simulator, engine, intelligence, API, hardening, concurrency chaos, connectors,
    per-viewer sessions, the AI4I check, natural experiments, Ask the Twin, incident reports, the cloud
    domain, docs.
  - 29 browser tests in Chromium, all passing: every page, the full demo, the domain switch, two viewers
    side by side, outage, reconnect, random clicking, an axe-core accessibility audit and narrow screens.
    The page smoke tests are also set up for Firefox and WebKit, but they could not run on the current
    Windows machine: Playwright's Firefox there cannot open a WebSocket even to a minimal test server, and
    WebKit is missing a Windows system library. Recheck them on Linux or in CI.
  - ruff, mypy and ESLint all clean.
- **Performance:** every step within its budget (README timings table, measured by
  `scripts/measure_timings.py`).
- **Load:** 25 and 50 simultaneous simulated viewers against one backend process, measured (README,
  "Many simultaneous viewers").
- **Gaps:** watched simulations share the CPU, so heavy load slows them (about 1.8 steps per second
  instead of 5 with 25 busy viewers and five simulations on a laptop); Edge and mobile browsers are not
  tested.

## Innovation and Originality (20%)

- **Correlation Trap benchmark:** the standard explainable-AI workflow (XGBoost + SHAP, top feature
  mapped to an action) against causal recommendations, both judged by the real simulator, losses included.
  The main comparison is the strongest predictive baseline (B3, predict-then-optimize: the
  same candidate actions scored by XGBoost), with two SHAP baselines (B1, B2) still reported, and two
  flags per method: made things worse than doing nothing, and "no action" while the risk was high.
- **Causal drift detection with live rewiring:** the twin notices its own structure is outdated,
  re-discovers it and invalidates old advice.
- **Glass-box UI:** every number traceable to its method, data window, parameters, timing and
  assumptions; ground truth shown only as a labelled check.
- **Incident report:** one click on an alert gives a report an engineer can file or hand over: the
  time, the machine state, the root-cause path, symptoms, the recommendation with its deadline,
  the alternatives considered, the confidence breakdown, how it was computed, the assumptions and,
  after an action, predicted versus observed (including whether a failure actually happened). The
  first page says the data is simulated.
- **One engine, two domains:** the brief names cloud infrastructure next to manufacturing. A simulated
  web service (request rate -> CPU -> queue -> latency -> errors -> outage, with cache and replica
  levers and log volume as the symptom) runs on the same engine, optimizer and UI.
- **Gap:** the individual methods are established (PCMCI, do-interventions, CUSUM); the originality is in
  combining them and proving the result.

## Problem Solving and Impact (20%)

- **Answers why, which lever and how much:** root-cause paths; the cheapest change below the risk
  target; time to effect, side effects and cost.
- **Measured advantage over the standard approach:** see the headline numbers.
- **Beyond manufacturing:** on the simulated cloud service the twin recovered the true graph, kept log
  volume as a symptom, and was compared with the strongest predictive baseline (B3) on high-risk moments
  judged by the real simulator (generated from `backend/data/cloud_results.json`):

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

  The first attempt on this domain failed (the outage cause was not found) and is reported in the
  README with how it was fixed.
- **Real-world path:**
  - Bring Your Own Data works on any CSV, with a "no ground truth" warning.
  - A live MTConnect connector and log replay are built and tested (against a stand-in agent).
  - On the third-party AI4I 2020 dataset, discovery found the documented failure mechanism.
- **Gaps:**
  - not validated on a real machine;
  - on AI4I, CausalTwin's advice still loses to XGBoost + SHAP overall: the optional spline failure model
    wins on power and overstrain failures but not on tool-wear failures;
  - no industry impact figures are given: the README states no downtime statistic without a linked source.

## User Experience (15%)

- **Pages:** eight, with a guided demo that navigates and highlights each beat.
- **States:** loading skeletons, error messages with Retry on every panel, and a visible connection
  status that reconnects on its own.
- **Domain selector** in the top bar switches the viewer's own simulation between the CNC spindle and
  the cloud service; on the cloud service the Control Room shows the readings along a request's path.
- **Incident export:** Markdown and PDF links on every risk alert and confirmed drift alert in the
  Control Room.
- **Honesty markers:** a Simulated badge everywhere (a "Live data" badge when connected to a machine);
  ground truth clearly labelled and absent for real data.
- **Accessibility:** no WCAG 2.1 A/AA violations found by axe-core on any page (including colour
  contrast); keyboard-scrollable lists; reduced-motion support.
- **Layout:** no horizontal scrolling at 1440, 1280, 1024 and 768 px (tested in Chromium).
- **Gaps:** automated audits do not replace testing with screen-reader users; phone widths not tested;
  Firefox and WebKit not rechecked on the current machine (see Technical Implementation).

## Scalability and Feasibility (10%)

- **Lightweight:** no GPU and no deep learning. A twin is a handful of equations, and a risk estimate
  takes milliseconds.
- **Small servers:** the Docker image runs within 512 MB. At a local stand-in for Render's free plan
  (0.1 CPU), the full demo takes about half a minute (docs/DEPLOYMENT.md).
- **Protected under load:** concurrency limits, timeouts, input and upload limits, and a live loop that
  pauses and reports instead of crashing.
- **Design for many machines** (one twin per machine, discovery only on drift, incremental refits): see
  the README.
- **New domains are cheap:** the cloud service needed a simulator and a domain description, not a new
  engine; its recommendation search takes milliseconds (README timings table).
- **Measured load:** 50 simultaneous viewers got every status answer and kept their live streams; heavy
  requests beyond two at a time got "busy, retry".
- **One simulation per viewer:** each browser tab gets its own private live simulation, demo and stream,
  so judges cannot disturb each other (tested with two browsers side by side).
- **Gaps:**
  - multi-machine operation is a design, not built;
  - private simulations are limited by CPU (4 by default, 2 on Render's free plan); later viewers share
    one, and the top bar says so.

## Presentation and Demo (10%)

- **Spoken script:** docs/DEMO_SCRIPT.md has a 3-minute script matched to the guided demo, a 30-second
  version, a backup plan and a video-recording checklist.
- **Deck:** docs/SLIDES_OUTLINE.md (7 slides with generated numbers).
- **Screenshots:** every page and the key demo beats, in `docs/screenshots/`.
- **Gaps (manual):**
  - the deck itself;
  - the backup video and README GIF;
  - the live deployment link (deployment was not part of this run, by request).

## Gaps found and fixed

- **Concurrency:** API threads, the demo and the background loop could change the live simulator at the
  same time. A lock now serializes every change, and a chaos test (4 threads, 160 random actions)
  passes.
- **Busy answers in the Advisor:** the Advisor asks for three heavy computations at once while the server
  runs two; the third got "busy, retry". The frontend now retries such an answer automatically.
- **Incident reports on a running server:** the report read the live session's lists while the live
  loop was adding to them, which can fail mid-way; it now works on a copy taken under the session lock.
- **Silent loop death:** a failing step used to stop the background loop silently. It now pauses,
  writes an error to the activity log and raises an alert.
- **Unbounded requests:**
  - What-if requests had no limits; a single one could exhaust the server.
  - BYOD uploads had no size limits.
  - Heavy requests had no timeouts.
- **A request crash:** a `NaN` in a request body caused a server error; it now gets a readable 422.
- **Error handling:**
  - Unexpected errors now return readable JSON that the browser can read (CORS headers included).
  - Pages could show endless loading skeletons when the backend was down; every panel now shows the
    error with Retry.
  - Browser requests had no timeout.
- **Small containers:** the demo's drift beat took more than 6 minutes under a 0.1-CPU limit because of
  spinning math-library threads; it now takes about 20 s.
- **Demo polish:**
  - the demo narration printed a raw Python dictionary;
  - a failed demo beat was skipped instead of retried.

## Further gaps closed

- **Two always-missed causal links found.** Rare tool-chipping jumps hid the effect of load and speed on
  tool wear. Jumps that a variable's causes cannot explain are now left out of its test and fit (and kept
  in its noise). Graph recovery is now 15 of 15 true links with no false ones, in all five scenarios.
- **Risk under-prediction investigated and quantified.** The cause is estimation noise in the failure
  model (about 90 failures), not a bias. Every risk estimate now includes the failure model's
  coefficient uncertainty, and the benchmark measures calibration (prediction against truth in every
  case). A longer training history was tried and rejected on the evidence (worse calibration, false
  drift confirmations).
- **Drift confirmation tightened.** Changes are confirmed only in the equation whose predictions drifted
  (all nine real faults still detected; no false confirmations in 60,000 fault-free steps).
- **AI4I 2020 stretch goal done**, with an honest result (see above).
- **Live machine connector built:** MTConnect and log replay, with a "Live data" mode in the UI.
- **Accessibility audit, other browsers and narrow screens**: tested and fixed (see User Experience).
- **Load test:** 25 and 50 viewers measured; heavy requests now work on a snapshot so the live loop
  keeps more of its pace (2.4 to 3.1 steps per second at 25 viewers).
- **Faster baseline training** (6.4 s to 1.4 s) with an identical decision threshold.
- **One simulation per viewer:** every browser tab has its own live simulation, so one judge's Reset,
  fault or demo no longer changes what others see (limited number; see Scalability).

## Gaps left (honest list)

- Not deployed (by request); `render.yaml`, Dockerfiles and docs/DEPLOYMENT.md are ready.
- No validation on a real machine (none available); the connector is tested against a stand-in agent.
- The default failure model is linear in its causes: threshold-type failures (AI4I) are advised poorly.
  An optional spline failure model handles thresholds in each discovered cause; failures driven
  directly by a lever (tool wear, speed) remain out of reach, because only sensors are screened as direct
  failure causes.
- The twin can under-predict risk in extreme states at the edge of its training data (visible in the demo
  next to the ground truth); intervals after an action are too narrow.
- Private simulations are limited by CPU (4 by default, 2 on Render's free plan); viewers beyond the
  limit share one. Many-machine operation is designed, not built.
- The cloud service is simulated and linear around its operating point, and it is compared with B3
  only (B1 and B2 need a spindle-specific mapping). Its first version needed a change to the simulator
  (independent error sources) before the outage cause could be found; the engine's settings were not
  changed. After a fault it had not seen, the twin can still be over-optimistic there, as on the spindle.
- The guided demo and Ask the Twin's template answers are written for the spindle.
- Incident report PDFs use a built-in font, so characters outside Latin-1 are replaced; reports are
  generated on demand, not stored.
- Manual items: deployment, slides, video, GIF and the live demo and video links in the README.
