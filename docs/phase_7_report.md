# Phase 7 Report - Making CausalTwin Judge-Proof

This phase makes targeted fixes so the results survive a technical judge's questions. All machine
data is still **simulated** unless stated. Every number below was produced by code in this repository;
the README's result tables are generated from the result files.

**Where the numbers were measured.** This phase ran on a different computer from Phases 1 to 6: a
Windows laptop with 16 logical CPUs, with the Python backend run inside Docker (the project's own
`python:3.11-slim` image plus ruff and mypy; Python 3.11.18, all 16 logical CPUs visible). The frontend checks ran on
Node.js 26 on Windows. Timings from earlier phases were measured on the original development laptop
and are not directly comparable with the ones here.

## Starting point

Measured before any Phase 7 change (commit `6b3f042`).

**Checks.** Backend: 96 tests passed (`python -m pytest -q`), `ruff check .` clean, `mypy causaltwin
tests` clean (64 source files). Frontend: `npm run lint` clean, `npx tsc --noEmit` clean, `npm run
build` succeeded (9 routes).

**Headline numbers** (from the result files, as shown in the README):

| Result | Value |
|---|---|
| CausalTwin reached the 10% target (true risk) | 28 / 30 (93%) |
| XGBoost + SHAP (naive top-feature rule) reached the target | 1 / 30 (3%) |
| Mean true risk after the action: CausalTwin / baseline / no action | 3.8% / 30.1% / 30.4% |
| Cases where the baseline blamed vibration | 22 / 30 |
| Causal graph recovery | 15 / 15 true links, no false links, SHD 0 |
| Injected faults detected and rewired | 9 / 9, median detection delay 3 steps (30 s) |
| AI4I 2020: CausalTwin / XGBoost + SHAP success | 37% / 65% |

**Benchmark reproducibility and time on this computer.** Re-running the benchmark here (to a scratch
file, without touching `data/benchmark_results.json`) reproduced every summary number above exactly,
and took 12.0 s (the README's 57.0 s was measured on the original laptop).

**Not present.** The task description refers to a reference script
`backend/scripts/experiment_stronger_baselines.py` and the numbers it produced. That script is not in
the repository, so the stronger baselines below were implemented from the task description and every
number reported for them was measured by the new code, not copied from the task description.

## A1. Fair, stronger baselines instead of a straw man

**Problem.** The headline compared CausalTwin with one baseline (B1) that maps XGBoost's top SHAP
feature to an engineer's action. At the 30 benchmark moments that feature was vibration (a symptom) in
22 cases and ambient temperature (not controllable, so "no action") in 6. A technical judge can fairly
call that a straw man.

**What changed.**

- `intelligence/baseline.py`: two new baselines on the same trained XGBoost model.
  - **B2, actionable SHAP** (`recommend_actionable`): the top SHAP feature among the four levers and
    tool wear (acted on with a tool change), with B1's rule for moving a lever.
  - **B3, predict-then-optimize** (`recommend_counterfactual`): CausalTwin's own candidate set
    (`build_candidates`: same single-lever grid, lever pairs, tool change and costs), every candidate
    scored by XGBoost, the same target (10%), planning margin (0.8) and ranking rule as the optimizer.
    A candidate changes only that lever's value in the feature row; a tool change sets tool_wear to 0.
    No action is chosen when the predicted risk is already at or below the target, or when no
    candidate lowers it (the optimizer's rule). The module docstring explains why B3 is the strongest
    fair predictive baseline.
  - `recommend_all` computes the SHAP values once and returns all three.
- `intelligence/benchmark.py`: every case evaluates CausalTwin and all three baselines on the same
  forks with the same seeds. Each method's result stores `no_action`, `worse_than_no_action` (true risk
  after > no-action true risk + 0.01, `BENCHMARK_WORSE_MARGIN`) and `false_reassurance` (chose no
  action while the true no-action risk was above the target). The summary has these counts and case
  lists for every method, CausalTwin included, and head-to-head results against each baseline. The
  single `winner` is now against B3. Identical actions are simulated once per case (forks with the same
  seed are deterministic, so this changes no number).
- API: `GET /recommend` returns `baseline_actions` (all three), `main_baseline` and `baseline_labels`;
  `baseline_action` is now B3. The guided demo's recommendation beat quotes B3. `GET /config` lists the
  three methods.
- Frontend: the Benchmark page has a method comparison table (all four methods), a highlighted callout
  listing every case where a baseline made things worse than doing nothing or said "no action" at high
  risk (computed from the results), one column per baseline in the per-case table, and all four methods
  in the charts and the verdict strip. The Advisor's baseline card has a B1 / B2 / B3 selector (default
  B3). The landing page's duplicated "93%" and "28 / 30" cards became one card for CausalTwin against
  B3 and one for the number of times a predictive baseline made things worse than doing nothing.
- Docs: `update_readme_results.py` rewrites the headline, quote and benchmark blocks with B3 as the
  main comparison, and a new generated `straw_man` block answers "Is your baseline a straw man?" in
  `docs/JUDGE_QA.md`. The README's problem statement, signature-feature text and architecture diagram,
  the slides outline, the final audit and the demo script (beat 3) name B3 where a single baseline is
  meant.
- Constants in `config.py`: `BASELINE_METHOD_LABELS`, `MAIN_BASELINE`, `BASELINE_ACTIONABLE_FEATURES`,
  `BENCHMARK_WORSE_MARGIN`.
- Tests (5 new, 2 extended): B2 only blames levers or tool wear and never vibration; B3's choice is the
  cheapest of the optimizer's candidates predicted below target x margin, with the predicted risk of
  the edited row; B3 does nothing at a calm state; `recommend_all` returns all three; the two flags on
  hand-made inputs; the end-to-end benchmark stores flags that match `outcome_flags` and summary counts
  that match the cases; `/recommend` returns all three baselines with B3 as the main one.

**Results** (30 cases, judged by the simulator; from `data/benchmark_results.json`):

| Method | Reached the 10% target | Mean true risk after | Mean cost | Worse than doing nothing | "No action" while true risk > 10% |
|---|---|---|---|---|---|
| CausalTwin | 28 / 30 (93%) | 3.8% | 6.6 | 0 | 0 |
| B3: predict-then-optimize (main) | 15 / 30 (50%) | 10.2% | 4.5 | 3 (cases 9, 14, 16) | 8 |
| B2: actionable SHAP | 17 / 30 (57%) | 14.4% | 5.7 | 6 | 0 |
| B1: naive SHAP (old baseline) | 1 / 30 (3%) | 30.1% | 2.5 | 1 | 6 |

Before this task the README compared 28 / 30 with 1 / 30. CausalTwin's and B1's numbers did not change
(the models retrain identically; every CausalTwin and B1 number matches the starting point).

- **Head to head with B3:** CausalTwin left a lower true risk in 14 cases, tied in 13 and was worse in
  3 (cases 0, 7, 27). In all 3 both methods reached the target; B3 changed the tool (cost 8.0) where
  CausalTwin's lever changes cost 2.9 to 3.9. In 12 of the 13 ties both changed the tool.
- **Where B3 fails, and why.** Its 8 "no action" cases had true no-action risks of 16% to 25%, while
  XGBoost predicted 2.3% to 8.8% for the same rows. Its 3 harmful actions lowered coolant flow or
  lubrication. Both follow from holding bearing and coolant temperature fixed while a lever moves:
  the model never sees the benefit of cooling, or the harm of less of it.
- **B2 reached the target more often than B3** (17 against 15) but left a higher mean true risk (14.4%
  against 10.2%), a higher failure rate (10.0% against 5.0%) and made things worse in 6 cases. B3 stays
  the main comparison because it searches every action CausalTwin searches; the generated straw-man
  block states this with the numbers, and the README headline adds that no predictive baseline reached
  the target in more than 57% of cases.
- **In the guided demo** (beat 3, demo seed), B3 says "No action: XGBoost predicts 0.4% failure risk"
  while the simulator's true risk within the horizon is 48.7% (CausalTwin predicts 34.7%). B1 blames
  bearing temperature and adds coolant (+25%); B2 blames lube rate (+25%). The demo script now points
  at this.

**Differences from the figures in the task description.** The task quoted, for B3, 50% success, 10.1%
mean true risk, 4 cases worse than doing nothing and 5 "no action needed" cases. Measured here: 50%,
10.2%, 3 and 8. The missing reference script could not be checked, but the stored predictions suggest
the reason for the "no action" difference: 5 of the 8 cases had an XGBoost prediction below 8% (the
target times the planning margin) and 3 had one between 8% and 10%. A rule that decides "no action"
against 8% would give 5. B3 here uses CausalTwin's own rule (decide against the 10% target, search
against 8%) so both methods are treated identically; this was decided from the optimizer's code, not
by trying both rules on the benchmark cases. B2 matched the task's figures exactly (17 / 30, 14.4%, 6
cases worse).

**Timings** (`scripts/measure_timings.py`, this computer; all within budget):

| Operation | Before (starting point, this computer) | After | Budget |
|---|---|---|---|
| Full benchmark (30 cases) | 12.0 s | 12.6 s (13.1 s in the results run) | 60 s |
| Recommendation search (optimizer) | not re-measured | 122 ms median | 1 s |
| What-if (200 rollouts) | not re-measured | 7 ms median | 200 ms |
| Baselines per `/recommend` call | B1 only: 1.5 ms median | all three: 10.7 ms median, 48.6 ms max | (inside the 1 s recommendation budget) |

The README's timing table now shows this computer's measurements (Linux in Docker, 16 logical CPUs), which are faster
than the original laptop's; the note under the table says where they were measured.

**What did not work or was not done.**

- The reference script `scripts/experiment_stronger_baselines.py` named in the task is not in the
  repository (see above).
- The Playwright end-to-end tests were updated (new Advisor selector, Benchmark comparison and callout,
  landing cards) but not run: no Playwright browsers are installed on this computer, and running them
  would also overwrite the screenshots in `docs/screenshots/`, which still show the old pages.
- The result files were rewritten on Linux, so `drift_results.json` and `validation_results.json` now
  have LF instead of CRLF line endings and appear as whole-file changes in git. Their content is
  unchanged apart from the NumPy-versus-tigramite agreement check, which moved by about 1e-8.

**Checks after A1.** Backend: 101 passed (96 before), ruff clean, ruff format clean, mypy clean.
Frontend: lint clean, `tsc --noEmit` clean, build succeeded.

## A2. Recommendations: uncertainty-aware selection, and the brief's wording

**What changed.**

- `optimizer.py` has two selection rules behind `OPTIMIZER_SELECTION_RULE` (config), and `recommend()`
  takes a `selection_rule` argument for comparisons:
  - **confidence** (new): an option qualifies only if at least `OPTIMIZER_REQUIRED_CONFIDENCE` = 0.8
    of its rollouts end at or below the target risk (the share is computed from each rollout's risk,
    which `batch_failure_risk` now returns as `per_rollout_risk`);
  - **margin** (Phase 3): the mean risk is at or below target x 0.8.
  The finalist re-check with independent noise uses the same rule. 0.8 was set before any run and was
  not tuned.
- Every recommendation also returns the **minimum effective change** (the smallest single-lever change
  that qualifies under the active rule, re-checked with the finalists' independent rollouts; `None`
  when no single lever qualifies) and the **least effective lever** (the lever whose best single
  change lowers the predicted risk least, flagged negligible below 1 point).
- Every recommendation has a computed **headline** in the brief's form, shown at the top of the
  Advisor card and as the first sentence of the guided demo's recommendation beats. In the demo
  (beat 3): "Reducing spindle_speed by 25% and increasing lube_rate by 25% is predicted to cut failure
  risk from 35% to 8% within 5 minutes; changing coolant_flow helps least (best case -7.8 points)." No
  single lever reaches the target at that moment, so the card says so instead of showing a minimum
  change. At low risk the headline reads "No change is needed: failure risk is predicted at ..."
- The Advisor card shows the minimum effective change and the least effective lever under the action.
- New script `scripts/compare_selection_rules.py` runs the benchmark once per rule on the same cases
  and seeds and writes `data/selection_rule_comparison.json`.
- Tests (3 new, 3 extended): both rules' qualification; the headline's form and numbers; the minimum
  effective change is the smallest qualifying single-lever change in the candidate table; the least
  effective lever matches the table; the optimizer runs under either rule and rejects an unknown one;
  the API returns the headline; the demo narration starts with it.

**Comparison of the two rules** (`data/selection_rule_comparison.json`; same 30 cases and seeds):

| Rule | Reached the target | Mean cost | Mean true risk after | After-action: mean predicted / true | MAE | Truth inside the 90% interval | Missed cases |
|---|---|---|---|---|---|---|---|
| margin (kept) | 28 / 30 | 6.58 | 3.8% | 3.5% / 3.8% | 1.1 points | 43% | 28, 29 |
| confidence, 0.8 | 24 / 30 | 6.14 | 5.1% | 4.7% / 5.1% | 1.2 points | 53% | 7, 19, 21, 27, 28, 29 |

**Decision: the margin rule stays active**, because success dropped with the confidence rule (the
task's condition). The confidence rule picked cheaper, smaller changes in 14 cases; 4 of them then
ended just above the target (true risk 10.1% to 12.3%), and it did not fix cases 28 and 29 either (it
chose an even cheaper lever pair in case 28, 15.7% true risk). The measured reason is the one A3
addresses: the rollouts are too narrow (the true risk after the action falls inside the 90% interval
in only 43% of cases), so "80% of rollouts at or below 10%" is a weaker requirement than it sounds.
The rule stays in the code and is re-measured after A3 (below).

**Problem 1 is therefore not solved by this task.** Cases 28 and 29 still miss the target with the
active rule (13.4% and 11.2% true risk). No other change was tried for them, because any rule picked
by looking at those two cases would be tuned on the benchmark.

**Checks after A2.** Backend: 104 passed, ruff and ruff format clean, mypy clean. Frontend: lint clean,
`tsc --noEmit` clean, build succeeded. Benchmark 13.2 s, recommendation search 118 ms median (budgets 60 s and 1 s).

## A3. Honest calibration: coefficient uncertainty, and the check on screen

**What changed.**

- `engine/causal_model.py`: every linear equation stores the approximate covariance of its
  (intercept, coefficients) at fit time (`ridge_covariance`; the formula is in its docstring:
  s2 A^-1 Xc'Xc A^-1 with A = Xc'Xc + penalty I on the centred design, the intercept's variance and
  covariance from the column means). The drift refit stores it too, for the coefficients it re-estimates.
- `engine/whatif.py`: every rollout draws each equation's intercept and coefficients from that
  covariance (`_equation_parameters`), on a random stream of its own (`WHATIF_EQUATION_PARAMETER_STREAM`),
  so the noise and failure-model draws are unchanged; switch `WHATIF_EQUATION_PARAMETER_UNCERTAINTY`
  (on). Both the single what-if and the optimizer's batched evaluator use it. The assumption text shown
  in the "How was this computed?" drawers says so.
- `intelligence/benchmark.py`: the calibration summary also records how many true risks fall below and
  above the interval, and the after-action check split by action kind (lever change or tool change);
  the README's calibration table shows both.
- Control Room: next to the ground-truth box, "Inside the twin's 90% interval: yes / no" and this
  session's running count ("this session: inside in N of M checks"), computed by the live loop each
  time the ground truth and the twin's risk are computed at the same step. The guided demo panel shows
  the interval and the result, and beats 2 and 5 say it in the narration, for example (beat 2):
  "Simulator ground truth (validation only): 48.7%, inside the twin's 90% interval (20.7%-50.7%)".
- Docs: the README limitation, the judge Q&A (how intervals are computed, and the limitations list)
  describe the new state.
- Tests (4 new, 1 extended): the covariance formula equals statsmodels' OLS covariance without a
  penalty; every fitted equation has a symmetric positive semi-definite covariance; with all covariances
  set to zero the rollouts equal the switched-off engine's exactly (the new stream leaves the others
  untouched); the live interval check counts correctly; demo beats 2 and 5 state the check.

**Result: the 80% after-action coverage target was not reached.** Benchmark calibration (30 cases):

| Twin prediction | Before A3: inside the 90% interval | After A3 | Mean absolute error before / after |
|---|---|---|---|
| Risk with no action | 87% | 90% (misses: 3 below, 0 above) | 4.1 / 4.0 points |
| Risk after its own action | 43% | 43% (misses: 16 below, 1 above) | 1.1 / 1.1 points |
| ... after a lever change (11 cases) | - | 91% (1 above: case 28) | 1.8 points |
| ... after a tool change (19 cases) | - | 16% (16 below) | 0.7 points |

The equation coefficients are estimated from thousands of rows, so their uncertainty is small and
drawing them hardly widens the intervals. The split shows where the after-action misses come from:
after a lever change the interval covers the truth in 10 of 11 cases; after a tool change the twin
predicts a small risk (mean 1.1%) and the truth is smaller still (mean 0.5%), below the interval in
16 of 19 cases. That is a limit of the logistic failure model (it cannot go as low as the real hazard
of a fresh tool), not of the coefficient uncertainty, and the misses are all far below the 10% target.
As the task asked, no factor was fitted on the benchmark cases to widen the intervals; the measured
values are reported.

**Selection rules re-measured after A3** (`data/selection_rule_comparison.json`): margin 28 / 30,
confidence 23 / 30 (one fewer than before A3). The margin rule stays active.

**Latency** (`scripts/measure_timings.py`): what-if 7 ms median (budget 200 ms), recommendation search
142 ms median, 176 ms slowest (was 118 ms; budget 1 s), benchmark 14.5 s (budget 60 s).

**Checks after A3.** Backend: 108 passed, ruff and ruff format clean, mypy clean. Frontend: lint clean,
`tsc --noEmit` clean, build succeeded.

## A4. No misleading screens when the risk is low

**What changed.**

- Root cause (Advisor and Graph Explorer): below the target risk the panel says "Risk is below the
  target; nothing to explain right now" and folds the current contributions behind "Show what
  contributes most anyway". The Graph Explorer then also stops highlighting a path on the graph.
  (Shared component `components/common/below-target.tsx`.)
- Ineffective levers (Advisor): shown only when the predicted risk is above the target; otherwise the
  panel explains that every lever would look ineffective only because the risk is already low.
  Symptoms are still listed: they are structural, not risk-dependent.
- Baselines: B1 and B2 now return "No action (its model predicts low risk): XGBoost predicts X%
  failure risk, at or below the 10% target." when their own predicted risk is at or below the target,
  in the API and the UI; B3 uses the same wording. The Advisor's baseline card shows "Would do:
  Nothing" in that case, and B3's note about frozen temperatures only appears when B3 acts.
- SHAP chart: always includes the blamed feature (outlined), red bars push the risk up and green bars
  push it down, sorted by signed value, with the axis labelled "pushes risk up / down (log-odds)".
- Tests: backend, all three baselines do nothing at a calm state and B1 still acts at a high-risk
  one, and the benchmark records that B1 and B2 always act there. Playwright, a new test opens the
  Advisor and the Graph Explorer at low risk and checks the new messages, the hidden ineffective-lever
  list, the baselines' "no action" and the folded contributions.

**The benchmark is not unaffected, contrary to the task's expectation, so B1 and B2 keep acting there.**
The benchmark's moments have a high true risk, but XGBoost's own prediction is at or below 10% at
several of them (B3's eight "no action" cases). Applying the low-risk rule to B1 and B2 in the
benchmark was measured with `run_benchmark(models, baseline_low_risk_rule=True)`: B1 would go from
1 / 30 to 0 / 30 (11 "no action" at high risk instead of 6), and B2 from 17 / 30 to 15 / 30 (8 "no
action" at high risk, 4 instead of 6 cases worse than doing nothing). Changing the baselines after
the fact in a way that lowers B2's success would undercut A1, so the benchmark keeps B1 and B2 as
defined in A1 (`baseline_low_risk_rule=False`, recorded in the results' settings), which is the more
favourable choice for them; the rule applies in the API and UI only. B3 always had the rule by design.
All benchmark numbers are unchanged by A4.

**End-to-end tests now run.** Playwright's Chromium was installed on this computer and the whole
Chromium suite was run against the backend (Docker) and the production frontend build: 25 of 25
passed, including the new low-risk test, the A1 Advisor and Benchmark checks (one A1 test used the
wrong ARIA role for the selector and was fixed), the accessibility (axe) checks on every page and the
full guided demo story. Firefox and WebKit were not run (not installed). The run refreshed the
documentation screenshots in `docs/screenshots/`, which now show the Phase 7 pages.

**Checks after A4.** Backend: 109 passed, ruff and ruff format clean, mypy clean. Frontend: lint clean,
`tsc --noEmit` clean, build succeeded; Playwright (Chromium) 25 passed. Timings: what-if 7 ms,
recommendation search 152 ms, benchmark 12.9 s (budgets 200 ms, 1 s, 60 s).

## A5. Deployment readiness and presentation gaps

**What changed.**

- **Fonts work offline.** `src/app/layout.tsx` loads Inter, Space Grotesk and JetBrains Mono with
  `next/font/local` from files committed under `frontend/src/fonts/` (the Latin, normal-style variable
  builds from the Fontsource 5.3.0 packages, 22-48 kB each), with their SIL Open Font License files and
  a README naming the source. Checked: `npm run build` succeeds with the network routed to a dead proxy,
  and the build output references no Google Fonts address. The demo script's backup plan mentions it.
- **Type check order.** Reproduced: on a tree without `.next/`, `npx tsc --noEmit` fails with "Cannot
  find name 'LayoutProps'". New script `npm run typecheck` (`next typegen && tsc --noEmit`) passes on the
  same tree. The README and `frontend/README.md` use it. (Earlier phase reports keep the command they ran.)
- **README placeholders.** The two `[source needed]` sentences are removed, not replaced: no statistic
  with a verified, linked source was added, and none was invented. The slides outline and the final audit
  now say to leave a number out rather than leave a placeholder.
- **Hosting plan.** `docs/DEPLOYMENT.md` section 9 gives exact steps for the two judged-demo options:
  (A) the Render 1 CPU / 2 GB instance (`1c-2g`) during the judging window with
  `CAUSALTWIN_MAX_SESSIONS=3`, switched back afterwards, with a warning that a Blueprint sync can
  reapply `render.yaml`'s values; (B) `docker compose` on the laptop behind two Cloudflare quick tunnels
  (API and frontend), with `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_WS_URL` and `CAUSALTWIN_CORS_ORIGINS`
  set to the tunnel addresses and the required rebuild. `render.yaml` is unchanged (`plan: free`). The
  Render plan name and sizes come from the existing section 1 (checked against Render's documentation);
  the Cloudflare and Render dashboard steps were not executed from here.

## Manual items for the human

These need a person, an account or a recording, and are not done:

1. **Deploy** (docs/DEPLOYMENT.md): Render backend and Vercel frontend, or option B of section 9; choose
   the judged-demo option and rehearse it once.
2. **Live demo link** in README.md line 8: `[live demo link: add after deployment, see docs/DEPLOYMENT.md]`.
3. **Demo video**: record it (docs/DEMO_SCRIPT.md, "Recording the backup video") and replace
   `[video link: add after recording, see docs/DEMO_SCRIPT.md]` in README.md line 9.
4. **GIF**: export the 10-second loop and replace `[GIF placeholder: ...]` in README.md line 13.
5. **Slides**: build them from docs/SLIDES_OUTLINE.md; use only numbers from the generated blocks, and
   any industry statistic only with a real, linked source.
6. **Optional**: Firefox and WebKit end-to-end runs (`npx playwright install firefox webkit`, then
   `npm run test:e2e`); only Chromium was run in this phase.

## End of Part A

Every result was regenerated in the required order (validation, benchmark with drift, AI4I, timings,
selection-rule comparison, README blocks; `update_readme_results.py --check` reports every block up to
date). Checks: backend 109 passed, ruff, ruff format and mypy clean; frontend lint, `npm run typecheck`
and build pass; Playwright (Chromium) 25 of 25 passed against the backend in Docker and the production
frontend build, which also refreshed `docs/screenshots/`. All timings are within budget (benchmark 13.9 s,
recommendation search 145 ms median, what-if 9 ms median).

# Part B - A non-linear failure model

## B1 diagnosis (before any code change)

Measured with the new `scripts/diagnose_ai4i.py` (`data/ai4i_diagnosis.json`), on the current code: the
same fit and the same action search as `scripts/run_ai4i.py`, judged by the documented rules.

**What the failure screen can see.** Only variables with the role "sensor" are screened as direct causes
of failure (`FAILURE_CANDIDATE_ROLES`; levers and environment are assumed to act through sensors). In
the AI4I mapping speed, torque and tool wear are levers, so the screen tests only four variables:
temperature difference (p = 2.7e-25, cause), power (p = 5.8e-29, cause), wear x torque (p = 1.4e-29,
cause) and process temperature (p = 0.67, not a cause). **Neither speed nor tool wear is ever a
candidate cause**; they reach the failure model only through power (torque x speed) and wear x torque.
The linear failure model is logit = -0.691 x temperature difference + 0.00071 x power + 0.00023 x wear
x torque - 2.77: risk rises steadily with power and with wear x torque.

| Failure mode | Rows | Removed | Median predicted risk with no action | What CausalTwin chose | Why it fails |
|---|---|---|---|---|---|
| HDF (heat dissipation) | 115 | 0 | 13.6% | torque down 89, speed down 25, no action 18, tool change 9 | The rule needs speed raised above 1,380 rpm. Speed enters only through power, whose coefficient is positive, so every action lowers speed or torque; 0 of 115 raised speed to the limit. HDF is still present after every action. |
| PWF, power below 3,500 W | 31 | 0 | 0.09% | no action in all 31 | A linear model says lower power is always safer, so low-power rows look very safe (100% predicted below the 5% target) and nothing is done. |
| PWF, power above 9,000 W | 64 | 45 | 22.5% | torque down 45, speed down 16, tool change 11, no action 8 | Lowering power is right; in 16 rows the predicted risk fell below the target before power fell below 9,000 W. |
| OSF (overstrain) | 98 | 83 | 25.3% | torque down 68, tool change 34, speed down 20 | Mostly right. Of the 15 misses, cutting torque or speed caused HDF (6) or low-power PWF (5), which the model cannot see; 3 kept OSF. |
| TWF (tool wear) | 46 | 4 | 3.4% | no action 30, torque down 12, tool change 4, speed down 2 | Only a tool change removes it. Tool wear is not a candidate cause and wear x torque is near the healthy level for these rows (65% predicted below the target), so a tool change was chosen in 4 of 46. |

**What a non-linear model on the same causes can and cannot fix.** A spline on power can express the
3,500-9,000 W window, so the low-power PWF rows (31) and the late stop in high-power rows (16) are
reachable, and the HDF/PWF side effects of OSF actions may shrink. HDF needs speed itself and TWF needs
tool wear itself; neither is a discovered cause (they are not even candidates), so a failure model that
uses only the discovered causes cannot fix them, linear or not. Changing which roles are screened would
change discovery, which this task does not allow; it is reported as the next step instead.

## B1 result: a spline failure model on the discovered causes

**What changed.**

- `engine/causal_model.py`: `SplineFailureModel`, a logistic regression on cubic B-spline features of
  each discovered failure cause (`SplineTransformer`, 5 knots at quantiles, the basis that duplicates
  the intercept dropped), optionally with the standardised product of every pair of causes; L2 penalty
  `FAILURE_SPLINE_C` = 1.0, intercept unpenalised. The parameter covariance is the inverse of the
  penalised Fisher information (formula in the docstring), so each what-if rollout draws its own
  parameters exactly as for the linear model. Each basis is tabulated on a 256-point grid over the
  training range and interpolated (constant beyond the range), which keeps it fast. Settings are in
  `config.py`; they were set before any run and not tuned on anything judged.
- **One interface for both failure models**: `logit(columns, parameters)`, `point_parameters()` and
  `local_coefficients(current, reference)`. `whatif.py` (single what-if and the optimizer's batched
  evaluator), the optimizer, root cause (slope between the normal level and the current value) and the
  AI4I search all go through it. The linear model keeps exactly its previous arithmetic (tested), and
  every simulator result reproduced unchanged with it.
- `EngineSettings.failure_model` ("linear" default, or "spline") and
  `CausalTwinEngine.with_failure_model(kind)`, a copy with only the failure model refitted on the same
  discovered causes, so comparisons are like for like.
- Explainable: the spline model's card carries one "how risk depends on this cause" curve per cause;
  `POST /byod/upload` takes `failure_model`, and the Data page has a "Failure model" choice and draws
  the curves for uploaded data.
- Scripts: `scripts/diagnose_ai4i.py` (the diagnosis above), `scripts/compare_failure_models.py`
  (simulator benchmark per failure model, `data/failure_model_comparison.json`); `run_ai4i.py` now
  scores the linear, spline and spline-with-products models; the README's AI4I table shows all of them.
- Tests (4 new, 1 extended): the spline model learns the AI4I power window (risk higher at both ends of
  the power range than at its safest point) and has a higher held-out AUC than the linear model on the
  same causes, with one curve per cause on its card; the spline model runs through both what-if paths
  (batched equal to single) and the optimizer; an unknown failure model is rejected; the linear model's
  logit through the interface is the plain logistic arithmetic; an upload with the spline model returns
  curves exactly when failure causes were discovered, and an invalid choice is a 400.

**AI4I 2020, per failure mode** (`data/ai4i_results.json`; 330 scored rows; judged by the documented
rules; fitted on the data only):

| Failed rows whose failure the action removes | Linear | Spline | Spline + products | XGBoost + SHAP |
|---|---|---|---|---|
| All scored rows | 123 (37%) | 184 (56%) | 179 (54%) | 213 (65%) |
| Heat dissipation (115) | 0% | 21% | 17% | 22% |
| Power (95) | 47% | 87% | 88% | 77% |
| Overstrain (98) | 85% | 93% | 94% | 82% |
| Tool wear (46) | 9% | 2% | 0% | 93% |
| Held-out AUC of the failure model | 0.814 | 0.909 | 0.931 | 0.964 (XGBoost) |

Wins and losses against XGBoost + SHAP with the spline model: it wins on power (87% against 77%) and
overstrain (93% against 82%), ties on heat dissipation (21% against 22%), and loses badly on tool wear
(2% against 93%), so it still loses overall (56% against 65%). Against the linear model it wins on
every mode except tool wear (2% against 9%). The diagnosis predicted the pattern: the power window is
now expressible; heat dissipation improved only partly, through power, because speed itself is not a
discovered cause; tool-wear failures need tool wear itself, which is not even a candidate cause. The
pairwise products raised the AUC but did not remove more failures.

**Simulator benchmark, per failure model** (`data/failure_model_comparison.json`; same engine, same
30 cases and seeds):

| | Linear | Spline | Spline + products |
|---|---|---|---|
| Reached the 10% target | 28 / 30 (missed 28, 29) | 28 / 30 (missed 13, 27) | 28 / 30 (missed 13, 27) |
| Mean true risk after the action | 3.8% | 1.5% | 1.4% |
| Mean cost | 6.59 | 7.46 | 7.62 |
| Held-out AUC of the failure model | 0.961 | 0.921 | 0.920 |
| No action: mean absolute error / truth inside the 90% interval | 4.1 points / 90% | 7.9 points / 50% | 7.7 points / 53% |
| After the action: truth inside the 90% interval | 43% | 3% | 7% |
| Recommendation search, median | 140 ms | 476 ms | 556 ms |

**Decision: the linear model stays the simulator's default.** The spline model reaches the target
equally often and leaves a lower risk, but it pays more for it, predicts less accurately (AUC, error)
and is much worse calibrated; the task's condition ("at least as good there") is not met. The simulator's
failure mechanism is close to logistic-linear in its causes, which is why the linear model fits it
better. The spline model is kept as an option for data with threshold-type failures (AI4I, uploads).
All timings stay within budget with either model.

**Not done, and why.** Making HDF and TWF fixable would need speed and tool wear as candidate direct
causes of failure, which changes discovery (`FAILURE_CANDIDATE_ROLES`). The task allows only the
discovered causes, so this is left as the next step, not attempted.

**Checks after Part B.** Backend: 112 passed, ruff, ruff format and mypy (`causaltwin scripts tests`,
79 files) clean; every result regenerated and the README blocks up to date. Frontend: lint,
`npm run typecheck` and build pass; Playwright (Chromium) 25 of 25 passed.

# Part C - Plus points

Parts A and B were committed and pushed before Part C started (`main` and `phase-7` at the same commit).

## C1. "Verified by intervention": setpoint changes as natural experiments

**What changed.**

- New module `engine/natural_experiments.py` (method in its docstring). A lever step larger than 4
  robust standard deviations of its usual steps is a setpoint change (the event log's
  `event_setpoint_change` marker adds rows); exactly one lever must change. A change is used only if no
  other setpoint change, maintenance-type event (maintenance, tool change, failure, fault injected or
  cleared, shift change) or machine stop falls in its window (10 steps before to 6 after); for one
  variable it is also skipped if that variable jumps by more than 6 robust standard deviations inside the
  window (the jump rule discovery already uses, `ROBUST_OUTLIER_Z`). For each change and variable, a line
  fitted over the 10 steps before gives the expected path; the deviation from it is measured 1 to 6
  steps after. Across changes the effect per unit lever change is the least-squares slope of the
  deviation on the lever change through the origin, with a t interval from the spread, Bonferroni-
  corrected over all lever-variable pairs (family-wise 5%). The fitted model's response to the same unit
  step gives the expected sign. Direct edges are "verified", "contradicted", "not detected" or "not
  testable"; pairs with no causal path in the graph are "no effect" or "unexplained effect"; pairs linked
  only through other variables are classified but not counted as edges.
- API: `GET /graph/interventional-evidence` (the event study runs once on the training history and is
  cached; each request compares it with the session's current graph and model). With the simulator, a
  separate `validation` part (labelled ground truth) gives each pair's true relation and the counts
  against the true graph. `POST /byod/upload` returns the same evidence for time-series uploads with
  control columns (their step changes are the setpoint changes).
- UI (Graph Explorer): a check badge on edges verified by intervention, a legend line with their count,
  and an "Intervention evidence" section in the edge drawer: number of clean changes, effect with
  interval, the model's predicted effect, the status, an event-study chart (3 steps before to 6 after,
  with the interval band), and, labelled with the ground-truth badge, the true graph's relation.
- Constants `NATURAL_EXPERIMENT_*` in `config.py`.
- Tests (5 new, 1 extended, 1 Playwright): a synthetic lever with a known effect is recovered and an
  unrelated sensor shows none; overlapping changes and maintenance events remove an event; on the
  training history and on an independent simulation every true lever edge is verified and no pair without
  a true causal path shows an effect; the endpoint returns statuses, curves and a separate validation
  part; uploads return the evidence; the Graph Explorer shows the badge and the drawer section.

**Results** (simulated data; counts printed by `tests/test_natural_experiments.py`):

| Data | Clean setpoint changes (load, speed, coolant, lube) | True lever edges verified | Pairs without a true causal path showing an effect |
|---|---|---|---|
| Training history (60,000 steps) | 150, 197, 149, 202 | 9 of 9 | 0 of 9 |
| Independent simulation (seed 4242) | 161, 213, 143, 162 | 9 of 9 | 0 of 9 |

On the training history 1,538 of 2,236 candidate changes were excluded as overlapping or disrupted.
No edge was contradicted. The two pairs linked only through other variables (load and coolant flow on
bearing temperature) show the expected indirect effects. The measured effects agree closely with the
twin's own predictions for the same step (for example coolant flow on coolant temperature: -0.307 per
L/min measured, -0.297 predicted). The endpoint answers in about 160 ms; no performance budget changed.

**Not done as first written, and why.** The first prototype pooled the per-event ratio "deviation
divided by lever change". On the training history it verified 7 of 9 true edges (both edges into tool
wear were missed) and showed 1 significant effect without a true path (lube rate on coolant temperature,
driven by a few events with very small lever changes). It was replaced, before any code was committed,
by the slope estimator (no division by small changes) and the per-variable jump rule (tool chips swamp
the slow wear effect). Because that choice was made after seeing simulated results, the final method was
also run on an independent simulation it had never seen (seed 4242); the result there is the same.

**Limits.** The event study measures total effects within 6 steps: a direct edge whose effect takes
longer would be "not detected" rather than verified, and an indirect path can show an effect without a
direct edge. Operators who change setpoints in reaction to a sudden change in the machine would bias the
estimate; the pre-change trend absorbs only slow drifts.

**Checks after C1.** Backend: 117 passed, ruff, ruff format and mypy (81 files) clean; README blocks up
to date; timings within budget (recommendation search 134 ms median, benchmark 12.3 s). Frontend: lint,
`npm run typecheck` and build pass; Playwright (Chromium) 26 of 26 passed.

## C2. Dose-response curves and an "act by" deadline

**What changed.**

- `optimizer.dose_response()` and `GET /dose-response`: for every lever, the predicted failure risk
  within the horizon for each change on the optimizer's single-lever grid (2% steps, up to each lever's
  largest allowed change, -30% to +30% for every lever here), at the current state, with its 90%
  interval and the no-change risk. It uses the optimizer's search seed and rollout count, so every point
  equals the corresponding row of the optimizer's candidate table (tested). Each curve marks its
  smallest change that qualifies under the optimizer's rule; the smallest of those is A2's minimum
  effective change (tested).
- The What-If Lab and the Advisor show the curves (one small chart per lever) with the target line,
  each lever's smallest working change, and the overall minimum effective change.
- "Act by": every recommendation that meets the target now carries `act_by`. The same action is
  re-evaluated started 0, 3, 6, ... 30 steps later (`ACT_BY_STEP_DELAY`), scoring the risk of a failure
  within the horizon from now, with the finalists' seed and rollouts, so the immediate start reproduces
  the recommendation's own risk (tested). The deadline is the last start before the first one that
  misses the target, stated as "Act within N minutes; after that, this fix is no longer enough." (or
  "Act now: started 30 s later, ..." when only the immediate start works). It is shown on the
  recommendation card and spoken in the guided demo's recommendation beat. It runs inside the
  recommendation search, so no second request is needed.
- Tests (2 new, 1 extended, 1 Playwright): the act-by deadline and its risks agree with the
  recommendation; the dose-response points equal the optimizer's candidate rows and the overall
  minimum equals the recommendation's minimum effective change; the endpoint returns one sorted curve
  per lever within -30% to +30%; the demo narration contains the act-by sentence; the What-If Lab shows
  the curves.

**In the guided demo** (beat 3, demo seed): the recommended change brings the predicted risk to 7.9%
if it starts now, 10.7% if it starts 3 steps (30 s) later, 13.5% after 6 steps and 34.8% after 30
steps (no effect within the horizon). The twin therefore says: "Act now: started 30 s later, this fix
is no longer enough." At that moment no single lever reaches the target under the margin rule, so the
dose-response curves show no minimum effective change: reducing spindle speed by 30% alone gives
8.5%, below the 10% target but above the rule's 8% planning threshold.

**Low risk.** When the no-change risk is already at or below the target, no change is needed, so no
curve claims a "minimum effective change" (`no_change_needed`); the panel says so and still shows how
each lever would move the risk (tested, also in Playwright). This was found on the first screenshot,
where every lever showed "smallest change that works: +2%" at 0% risk, the problem task A4 fixed
elsewhere.

**Timings** (`scripts/measure_timings.py`): the recommendation search, act-by included, 124 ms median
and 193 ms slowest (budget 1 s); dose-response curves 14-39 ms; benchmark 12.0 s (budget 60 s). All
benchmark and AI4I results are unchanged.

**Checks after C2.** Backend: 120 passed, ruff, ruff format and mypy (81 files) clean; README blocks up
to date. Frontend: lint, `npm run typecheck` and build pass; Playwright (Chromium) 27 of 27 passed.

## C3. "Ask the Twin": a grounded assistant

**What changed.**

- New `api/assistant.py` (design in its docstring). Seven tools call the twin's existing functions on
  the viewer's session: `current_state`, `causal_graph`, `root_cause`, `what_if` (one lever, a percent
  change), `recommendation` (computed, not stored or applied), `edge_evidence` (direct edge, causal path,
  symptom status, and the C1 natural-experiment evidence for levers) and `benchmark_summary`.
- Optional language model: Groq's OpenAI-compatible chat API over `httpx`, enabled only when both
  `GROQ_API_KEY` and `CAUSALTWIN_ASSISTANT_MODEL` are set (documented in both `.env.example` files,
  passed through `docker compose`, and in `docs/DEPLOYMENT.md` for Render; `render.yaml` is unchanged).
  Only the question and that turn's tool results are sent. The system prompt allows only numbers from
  tool results and requires "I can't compute that." when no tool fits.
- Strict grounding: every number in the model's answer must match a number from a tool result of the
  same turn (rounding allowed, a probability may be written as a percentage, the sign may differ) or a
  number in the question. Identifiers such as "B3" or "t-1" are not numbers. If any number fails, the
  answer is withheld and the template answer is shown with a note naming the numbers.
- Template answers (no key, model unreachable, or answer withheld) built from the same tools cover "Why
  is risk rising?", "What if I cut load by 10%?", "Is vibration a cause?", "What should I do?" and "How
  did the benchmark go?"; anything else gets "I can't compute that." with the list of supported
  questions. Every answer lists its tool calls with their full results.
- Rate limit: 6 questions per minute per session and 30 overall (HTTP 429 beyond).
- API: `POST /assistant/ask`, `GET /assistant/status` (whether a model is configured; never the key).
- UI: an "Ask the Twin" button in the top bar opens a chat panel on any page, with suggested questions,
  the answer's source (language model or template), any note, and an expandable "How I got this" with
  each tool call and its output.
- Tests (6 new, 1 Playwright): number reading (percentages, thousands, identifiers); grounding accepts
  rounded tool values and rejects a computed difference; the template answers for all five question types
  use the right tool and contain only grounded numbers; with a mocked model, a grounded answer is kept
  and an answer containing a number no tool returned ("42.5%") is replaced by the template answer, as is
  an answer with a number but no tool call; the endpoint answers, rate-limits and validates; the panel
  answers a suggested question and shows the tool call.

**Not tested against the real Groq service.** No API key was available here, so the model path was
tested only with the mocked model; the request format follows Groq's OpenAI-compatible chat
completions with tools. The template mode (the default without a key) was exercised in the API and in
the browser.

**Checks after C3.** Backend: 126 passed, ruff, ruff format and mypy (83 files) clean; README blocks up
to date. Frontend: lint, `npm run typecheck` and build pass; Playwright (Chromium) 28 of 28 passed.

## C4. One-click incident report

**What changed.**

- New `api/incident_report.py` and `GET /incident-report?alert=<id>&format=md|pdf`: a report for one
  alert of the viewer's session, as Markdown or PDF (`fpdf2==2.8.4`, added to `requirements.txt`),
  downloaded as an attachment. Only risk alerts and confirmed drift alerts can be exported; a suspected
  drift, an error alert or an unknown id returns 404.
- Every alert now carries an `alert_id`. An applied recommendation records what was predicted when it
  was applied (headline, risk before, predicted risk after, horizon) and the simulator's ground-truth
  risk with the action in place (validation only; absent for uploaded data).
- Contents, in order: the SIMULATED DATA label as the first paragraph (uploaded data gets a "Live
  data from ..." line instead); the alert, its time and step, the graph version used and the risk
  predicted when the alert fired; the machine state at the alert; the twin's risk with its 90% interval
  and the labelled ground truth; the root-cause paths; the symptoms; for drift alerts, what changed
  (edge table, when it was first suspected and when it was confirmed); the recommendation in the brief's
  format (headline, act-by sentence, explanation, cost, time to effect, side effects, paths); the
  alternatives considered (top 6 of all evaluated options, minimum effective change, least effective
  lever); the confidence breakdown; predicted versus observed after an apply; how it was computed
  (method, data window, rollouts, search settings and time); and the assumptions.
- UI: the Control Room's alert feed shows "Markdown" and "PDF" links on every risk alert and confirmed
  drift alert.
- Tests (2 new, 1 extended, 1 Playwright extended): the PDF renderer handles headings, quotes, tables and
  characters outside Latin-1; only risk and confirmed drift alerts are reportable; after the guided demo
  the risk report has the SIMULATED DATA label on its first page, every section, the apply step, the
  observed outcome and the ground truth with the action in place, and its PDF is a PDF; the drift report
  names coolant_flow and the confirmation step; a suspected drift and an unknown id return 404; in the
  browser, the export links appear after the demo and the PDF link returns a PDF.

**Problems found while building it, and what was done.**

- The analysis applies today's twin to the state at the alert. After the demo's drift rewires the graph,
  the first risk alert's analysis showed 34.5% while the alert had fired at 13.4%. The report now also
  states the risk predicted when the alert fired, and says when the graph has changed since the alert
  (version 1 then, version 2 now), so the two numbers are not confused.
- "Predicted versus observed" first showed only the risk estimates at the end of the window, which are
  forecasts for the next window, not an observation of this one. It now shows the predicted risk, the
  simulator's ground truth recorded at the apply with the action in place (and whether it is inside the
  predicted 90% interval), and the observed outcome of the window (failure or not, from the live data),
  with a note that one window is a single yes-or-no outcome and cannot confirm or refute a probability
  on its own. In the guided demo: predicted 7.9% (90% interval 5.0% - 11.8%), ground truth 11.7%, inside
  the interval but above the 10% target; no failure was observed in the window.
- The drift section printed "change detected at step 292" in a report about an alert at step 892. Both
  were correct (first suspected at 292, confirmed at 892 after collecting 600 steps), but unexplained;
  it now states both.
- The headline could read "best case -0.0 points"; it now reads "0.0".
- The report read the session's live lists while the live loop could be adding to them, which can fail
  mid-way on a running server (the tests pause the loop, so they did not show it). The report now copies
  what it needs under the session lock and builds from the copy. Checked once by hand against a running
  server with a WebSocket viewer attached: 40 exports while the live loop advanced from step 903 to
  1087, all returned 200, with no errors in the server log. There is no automated test for this race.
- The low-risk Playwright test failed once during C4: with the risk below the target and no
  risk-increasing path, the Advisor's root-cause panel showed "No risk-increasing causal path right now"
  instead of the below-target message. Both cases now sit inside the below-target fold.

**Limits.** The PDF uses the built-in Helvetica font, so characters outside Latin-1 are replaced (the
report text itself uses ASCII arrows). The report is generated on demand and not stored.

**Timings** (one-off script after the guided demo, median of 5 requests per alert): Markdown 129-188 ms,
PDF 173-230 ms, 2-3 PDF pages for the demo's three reportable alerts. The export runs as a heavy request
in a worker thread, outside the live loop. The what-if, recommendation and benchmark code is unchanged
apart from the headline wording; the full regeneration runs at the end of Part C.

**Checks after C4.** Backend: 128 passed, ruff, ruff format and mypy (85 files) clean; README blocks up
to date. Frontend: lint, `npm run typecheck` and build pass; Playwright (Chromium) 28 of 28 passed.

## C5. A second domain: a simulated cloud service

**What changed.**

- New `simulator/cloud.py`: a simulated web service with a known causal graph (`CLOUD_TRUE_EDGES`, which
  mirrors its equations): request_rate -> cpu_util -> queue_depth -> latency_ms -> error_rate -> outage,
  with two levers, cache_hit_rate (-> cpu_util, lag 1) and replica_count (-> cpu_util, lag 2: new replicas
  warm up), and a symptom, log_volume, driven by traffic and errors and causing nothing. Every effect is
  first-order and lagged, like the spindle's. Outages stop the service for a restart (`machine_running` 0,
  then a `maintenance` event, both regime breaks). Two faults change the structure (cache_node_loss keeps
  20% of the cache's effect; noisy_neighbor makes each request cost 50% more CPU), and there are four
  scenarios (normal, traffic_spike, under_provisioned, cache_degradation). It has the spindle simulator's
  interface (intervene, fork, faults, sensor / event / ground-truth tables). The outcome column keeps the
  engine's name, `failure`; here it means an outage. All constants are in `config.py` and illustrative.
- New `domains.py`: a `DomainSpec` per domain (variables and units, levers with ranges and costs, the
  optional maintenance action, faults, scenarios, the symptom, the true graph, how to build a simulator).
  The optimizer (`recommend`, `dose_response`, `build_candidates`), the baseline (B3), the benchmark's
  situation search and evaluation, the live loop, the API, the incident report and the assistant take a
  domain, with the spindle as the default. The causal engine itself was not changed: it never reads the
  domain and discovers the structure from data in both. Only preprocessing learned the cloud variables'
  units and default roles.
- New `intelligence/cloud_twin.py` and `scripts/run_cloud.py`: train (and cache) the cloud twin and its
  baseline, compare the discovered graph with the true graph, check the symptom, and run the smaller
  benchmark (CausalTwin against B3, judged by forks of the real simulator, every case reported) into
  `data/cloud_results.json`. B1 and B2 are not run here: their feature-to-action mapping (for example
  "vibration -> damping") exists only for the spindle. B3 needs only the domain's levers and costs.
- API: `GET /domains`, `POST /domain` (switches the viewer's own simulation: a fresh run with that domain's
  trained models, loaded on first use), `GET /cloud-results`; `/config`, `/validation/true-graph`, faults,
  scenarios, the natural-experiment evidence and the data-quality report follow the session's domain.
  The guided demo is written for the spindle and answers 409 on the cloud service. `precompute.py` also
  builds the cloud model cache and results, so a fresh container switches quickly.
- UI: a domain selector in the top bar (CNC spindle / Cloud service). On the cloud service the Control
  Room shows the readings along a request's path instead of the spindle drawing (the layout of the
  service, not its causal graph), the Guided demo button is disabled with the reason, the assistant
  suggests cloud questions ("What if I add replicas by 20%?", "Is log volume a cause?"), and the
  Benchmark page has a "Second domain" section with every cloud case. A generated README block shows the
  cloud results.
- Tests (11 new, 1 Playwright): the simulator is reproducible and forks repeat the future; forcing
  log_volume changes no other variable and not the hazard; replicas act after 2 steps and lower CPU,
  queue, latency, errors and the hazard; outages and restarts; faults and scenarios; the true graph; the
  domain specs equal the config; cloud candidates use only cloud levers and costs and have no tool change
  (the spindle keeps its); the unchanged engine and optimizer recommend on the cloud twin within the 1 s
  budget; every summary number in `cloud_results.json` follows from its cases; a session switches to the
  cloud service and back through the API while the shared session stays on the spindle; in the browser,
  the selector switches the Control Room, Graph Explorer (9 nodes), Advisor and Benchmark page.

**Seed discipline.** The simulator's constants were checked only on a tuning seed (3901, or 3901-3905
where stated); the twin is trained on 3101, and the benchmark cases come from runs seeded from 9100. Three
constants were changed on the tuning seed before the first training run, each for a stated reason, not to
improve a judged result: the outage intercept from -3.0 to -2.5 and the training run from 30,000 to
60,000 steps (32 outages in 30,000 steps were too few for a powered failure model; with both changes there
were 94 outages in 60,000 steps, and 132 to 151 after the changes below), and the under-provisioned
scenario's final replica ceiling from
7 to 5 plus traffic growing by 300 requests/s over the run (its largest true risk on the tuning seed was
13.8%, then 14.4% with the lower ceiling alone, so it produced no benchmark situations at the 15% screen;
29.5% with the growth).

**The first attempt failed.** Trained on seed 3101 (153 outages), the twin recovered every edge between
the variables, with the right lags and nothing extra, but not error_rate -> outage: it found no outage
cause at all. Its recommendations could not lower the risk: 0 of 12 cases reached the target, against 5
of 12 for B3, which left the lower true risk in 9 cases (CausalTwin in 1, 2 ties). Its symptom check
"passed" only vacuously (with no cause found, every correlated variable counts as a symptom).

Diagnosis, on the training model and five tuning seeds: error_rate always had the smallest p-value in the
failure screen (0.0009 to 0.07; 0.014 on the training seed, against alpha 0.01), but it was found on only 2
of the 5 tuning seeds. The screen tests every sensor's lags jointly in one logistic regression, and in this
chain cpu_util, queue_depth, latency_ms, error_rate and log_volume are each close to a lagged copy of the
one before, so with about 150 outages the direct cause is hard to separate from its mediators. That is a
real limitation of the engine, and it is shown here rather than hidden. The method's settings were not
changed for this domain (that would defeat the purpose). Two changes to the domain were compared on the
tuning seeds: twice the data (120,000 steps) found the cause on 4 of 5; giving the error rate independent
sources (its process noise from 0.05 to 0.12, standing for failing dependencies and bad releases, which
real services have) found it on 5 of 5, with p below 1e-11. The second was kept, the twin retrained on
3101 and the benchmark run once.

**Results** (`data/cloud_results.json`, also in the README):

- Graph recovery on the training seed (60,000 steps, 172 outages): 9 of 9 true edges, precision 1.00, lag
  accuracy 1.00, nothing missed or extra. (On the tuning seed the same settings also found two extra
  lag-3 edges into queue_depth.) error_rate is the only discovered outage cause; log_volume is listed as a
  symptom, and halving it changes the predicted risk by 0.0 points.
- Benchmark, 12 high-risk moments (4 per stressed scenario), 8 simulator futures each:

| | CausalTwin | B3: predict-then-optimize |
|---|---|---|
| Reached the 10% target | 9 / 12 | 3 / 12 |
| Mean true risk after the action (no action: 21.6%) | 10.3% | 15.2% |
| Mean cost (illustrative) | 11.1 | 5.9 |
| Worse than doing nothing | 0 | 1 |
| Did nothing while the true risk was above the target | 0 | 1 |

  Head to head: CausalTwin left the lower true risk in 10 cases, with 2 ties and none for B3. By
  scenario, CausalTwin reached the target in 3, 4 and 2 of 4 cases (traffic_spike, under_provisioned,
  cache_degradation), B3 in 0, 2 and 1. CausalTwin spends more: it moves both levers by up to 30%,
  because its model shows that smaller moves do not reach the target. B3's XGBoost model holds CPU,
  queue and latency at their current readings when a lever moves, so it sees too little benefit and
  stops short (the same mediator problem as on the spindle).
- The three misses: in cases 3 and 9 the twin itself predicted that its best option stays above the
  target (14.6% and 12.8%; true 12.5% and 10.5%). In case 11 (cache_degradation, after the cache_node_loss
  fault) it predicted 9.9% but the true risk was 30.5%: the twin learned the cache's effect before the
  fault, which removed most of it, the same blind spot as the spindle's coolant clog. In the live loop,
  drift detection is what catches this; a one-shot benchmark case does not. B3 did nothing in that case,
  with a true risk of 45.6%.
- Calibration: the twin's 90% interval held the true risk in 11 of 12 cases both before and after the
  action (after: mean predicted 9.4%, true 10.3%, mean absolute error 2.7 points). Before the action the
  mean error is +1.2 points, but across these 12 high-risk moments the predicted and true no-action risks
  are negatively correlated (-0.31): within this narrow range the twin does not rank the cases' risks
  well. B3's XGBoost model has a held-out AUC of 0.911 on this domain.

**The spindle's results are unchanged.** After C5, every result was regenerated in order (validation,
benchmark with drift, AI4I, the cloud check, timings, README). Apart from timing fields, the validation,
benchmark, drift, AI4I and true-graph files are identical to the ones from before C5, so the shared code
changes (domain parameters with the spindle as the default) did not alter any spindle number.

**Timings** (`scripts/measure_timings.py`, now with cloud rows): on the cloud service, one what-if takes
6 ms median (budget 200 ms), the recommendation search 31 ms median and 71 ms slowest (budget 1 s; fewer
candidates, with two levers and no tool change), and the whole cloud check 4.5 s (budget 60 s). Training
the cloud twin takes about 4 s.

**Found while testing C5.** The Advisor asks for three heavy computations at once (recommendation, root
cause, dose-response) while the server runs at most two; the third was answered "busy, retry", and the
low-risk Playwright test failed when that hit the root-cause panel. The server answers 503 only in this
case and before starting any work, so the frontend now retries such a request up to 3 more times after
0.8, 1.6 and 2.4 s.

**Limits.** The cloud simulator is linear around its operating point (real queues are not); replica count
is a continuous capacity value; the domain is simulated with illustrative constants; only B3 is compared;
the guided demo and the assistant's template answers are written for the spindle (the assistant's tools
work on both); and the first fix needed a change to the simulator, not to the method, which is reported
above as such.

**Checks after C5.** Backend: 139 passed, ruff, ruff format and mypy (90 files) clean; README blocks up to
date. Frontend: lint, `npm run typecheck` and build pass; Playwright (Chromium) 29 of 29 passed.
