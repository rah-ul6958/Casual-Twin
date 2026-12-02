"""Single source of truth for every constant used by CausalTwin.

All physical constants, units, and ranges below are ILLUSTRATIVE and chosen to be
physically plausible for a CNC milling spindle. They are NOT taken from any real
machine datasheet and do not claim compliance with any industry standard.
"""

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
SAMPLES_DIR = DATA_DIR / "samples"
TRUE_GRAPH_PATH = DATA_DIR / "true_graph.json"

# ---------------------------------------------------------------------------
# Time and reproducibility
# ---------------------------------------------------------------------------
SECONDS_PER_STEP = 10  # 1 simulation step = 10 seconds of machine time
STEPS_PER_DAY = 24 * 3600 // SECONDS_PER_STEP  # 8640 steps
STEPS_PER_SHIFT = 8 * 3600 // SECONDS_PER_STEP  # 2880 steps (8 hour shift)
SETPOINT_EDGE_MARGIN = 2.0  # new setpoints stay this many adjustment spreads inside the lever range
SIMULATION_START_TIME = "2026-01-05 06:00:00"
DEFAULT_SEED = 42
DEFAULT_N_STEPS = 20_000
RANDOM_BLOCK_SIZE = 16_384  # how many random numbers are pre-drawn at once (speed)

# ---------------------------------------------------------------------------
# Variables (illustrative units and normal operating ranges)
# ---------------------------------------------------------------------------
LEVER_NAMES: tuple[str, ...] = ("load_pct", "spindle_speed", "coolant_flow", "lube_rate")
ENVIRONMENT_NAMES: tuple[str, ...] = ("ambient_temp",)
INTERNAL_SENSOR_NAMES: tuple[str, ...] = (
    "motor_current",
    "coolant_temp",
    "bearing_temp",
    "vibration",
    "tool_wear",
)
OUTCOME_NAME = "failure"
MEASURED_VARIABLES: tuple[str, ...] = ENVIRONMENT_NAMES + LEVER_NAMES + INTERNAL_SENSOR_NAMES

VARIABLE_INFO: dict[str, dict[str, object]] = {
    "ambient_temp": {"type": "environment", "unit": "deg C", "normal_range": (22.0, 38.0)},
    "load_pct": {"type": "control", "unit": "%", "normal_range": (40.0, 100.0)},
    "spindle_speed": {"type": "control", "unit": "rpm", "normal_range": (1500.0, 4500.0)},
    "coolant_flow": {"type": "control", "unit": "L/min", "normal_range": (8.0, 30.0)},
    "lube_rate": {"type": "control", "unit": "relative units", "normal_range": (0.5, 1.5)},
    "motor_current": {"type": "sensor", "unit": "A", "normal_range": None},
    "coolant_temp": {"type": "sensor", "unit": "deg C", "normal_range": None},
    "bearing_temp": {"type": "sensor", "unit": "deg C", "normal_range": (40.0, 65.0)},
    "vibration": {"type": "sensor", "unit": "mm/s RMS", "normal_range": None},
    "tool_wear": {"type": "sensor", "unit": "minutes of cutting", "normal_range": None},
    "failure": {"type": "outcome", "unit": "0/1", "normal_range": None},
}
BEARING_ALARM_TEMP = 80.0  # deg C, alarm zone starts here (illustrative)

# Physically sensible bounds used by tests and by the simulator's clipping.
PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "ambient_temp": (0.0, 60.0),
    "load_pct": (0.0, 100.0),
    "spindle_speed": (0.0, 4500.0),
    "coolant_flow": (0.0, 30.0),
    "lube_rate": (0.0, 1.5),
    "motor_current": (0.0, 80.0),
    "coolant_temp": (0.0, 90.0),
    "bearing_temp": (0.0, 150.0),
    "vibration": (0.0, 30.0),
    "tool_wear": (0.0, 2000.0),
}

# ---------------------------------------------------------------------------
# Events and faults
# ---------------------------------------------------------------------------
EVENT_TYPES: tuple[str, ...] = (
    "maintenance",
    "tool_change",
    "setpoint_change",
    "shift_change",
    "failure",
    "fault_injected",
    "fault_cleared",
)
FAULT_NAMES: tuple[str, ...] = ("coolant_filter_clog", "lube_leak", "bearing_damage")

# ---------------------------------------------------------------------------
# Ingestion and data quality
# ---------------------------------------------------------------------------
COLUMN_ROLES: tuple[str, ...] = ("control", "environment", "sensor", "outcome", "ignore")
TIME_COLUMN_CANDIDATES: tuple[str, ...] = ("timestamp", "time", "datetime", "date")
FLATLINE_MIN_RUN = 30  # this many identical consecutive values counts as a flatline
STEPS_SINCE_MAINTENANCE_COLUMN = "steps_since_maintenance"
EVENT_INDICATOR_PREFIX = "event_"
# Rows flagged by these events are regime breaks (for example a tool reset), not dynamics.
REGIME_BREAK_EVENTS: tuple[str, ...] = ("tool_change", "maintenance")
MACHINE_RUNNING_COLUMN = "machine_running"

# ---------------------------------------------------------------------------
# Causal engine (Phase 2)
# ---------------------------------------------------------------------------
# Discovery
DISCOVERY_WINDOW_STEPS = 3000  # PCMCI runs on the most recent window
TAU_MAX = 3  # longest lag considered, in steps
DISCOVERY_ALPHA = 0.01  # significance level for keeping an edge
DISCOVERY_N_JOBS = 5  # parallel worker processes for PCMCI (one per target variable); 1 = sequential
# Rare jumps that a variable's causes cannot explain (for example tool chipping) would drown the
# small effects of its real causes. When testing and fitting a variable's causes, rows whose residual
# lies beyond ROBUST_OUTLIER_Z robust standard deviations (1.4826 x MAD) are left out, but only if
# they are rare (at most ROBUST_MAX_OUTLIER_SHARE of the rows). They stay in the equation's noise.
ROBUST_OUTLIER_Z = 6.0
ROBUST_MAX_OUTLIER_SHARE = 0.05

# Natural experiments (Phase 7, task C1): operator setpoint changes used as interventions.
NATURAL_EXPERIMENT_PRE_STEPS = 10  # steps before a change used to fit each variable's trend
NATURAL_EXPERIMENT_POST_STEPS = 6  # the effect is measured 1 to this many steps after the change
NATURAL_EXPERIMENT_CHANGE_Z = 4.0  # a lever step larger than this many robust sds is a setpoint change
NATURAL_EXPERIMENT_ALPHA = 0.05  # family-wise, Bonferroni-corrected over all tested lever-variable pairs
NATURAL_EXPERIMENT_MIN_EVENTS = 8  # fewer clean events than this: the pair is "not testable"
NATURAL_EXPERIMENT_CURVE_FIRST_LAG = -3  # the event-study curve starts this many steps before the change
# Events of these kinds inside an event's window make it unusable (another intervention or a disruption).
NATURAL_EXPERIMENT_BLOCKING_EVENTS: tuple[str, ...] = (
    "maintenance",
    "tool_change",
    "failure",
    "fault_injected",
    "fault_cleared",
    "shift_change",
)
# Failure model (binary, rare): uses a longer history than the PCMCI window, because a
# 3,000-step window holds too few failures (measured in the Phase 1 report).
FAILURE_HISTORY_MAX_STEPS = 100_000
FAILURE_MIN_EVENTS = 15  # below this the failure model is not fitted (reported, not guessed)
# Failure model on the discovered causes (Phase 7, task B1): "linear" (logistic) or "spline" (logistic
# on cubic B-spline features of each cause, optionally with pairwise products). The spline settings
# were chosen before any run and are not tuned on any judged result.
FAILURE_MODEL_KIND = "linear"
FAILURE_MODEL_KINDS: tuple[str, ...] = ("linear", "spline")
FAILURE_SPLINE_KNOTS = 5  # knots per cause, at quantiles of the data
FAILURE_SPLINE_DEGREE = 3
FAILURE_SPLINE_INTERACTIONS = False  # add the standardised product of every pair of causes
FAILURE_SPLINE_C = 1.0  # inverse L2 penalty strength of the spline logistic fit
FAILURE_SPLINE_GRID_POINTS = 256  # each basis is tabulated on this many points and interpolated
# Only measured sensors are screened as direct failure causes: levers and environment are
# assumed to act on failure through sensors. Fewer parameters keep the test powered.
FAILURE_CANDIDATE_ROLES: tuple[str, ...] = ("sensor",)
# Lags of a failure cause whose log-likelihoods differ by less than this are statistically
# indistinguishable (half the 95% chi-square(1) critical value); the shortest is used.
FAILURE_LAG_TIE_TOLERANCE = 1.92
# Correlation graph
CORRELATION_THRESHOLD = 0.3  # |lagged Pearson r| needed for a correlation edge between sensors
FAILURE_CORRELATION_HORIZON = 30  # failure correlations use "failure within the next N steps"
FAILURE_CORRELATION_THRESHOLD = 0.1
# Edge confidence (moving-block bootstrap)
BOOTSTRAP_BLOCK_LENGTH = 50
BOOTSTRAP_RESAMPLES = 20
BOOTSTRAP_MIN_CONFIDENCE = 0.6  # below this an edge is marked "uncertain"
BOOTSTRAP_SEED = 7
BOOTSTRAP_THREADS = 4  # threads for the failure-model resamples (measured fastest on an 8-core laptop)
# Causal model fitting
RIDGE_PENALTY = 1e-3
HOLDOUT_FRACTION = 0.2  # final share of the window kept out for R squared
RESIDUAL_SAMPLE_LIMIT = 5000  # residuals kept per equation for Monte Carlo noise
# What-if engine
WHATIF_HORIZON = 30  # steps (5 minutes)
WHATIF_ROLLOUTS = 200
# Each rollout draws its own failure-model coefficients from their estimated sampling
# distribution (normal, with the fit's covariance), so the risk and its interval include the
# uncertainty that comes from having seen only a limited number of failures.
WHATIF_FAILURE_PARAMETER_UNCERTAINTY = True
WHATIF_PARAMETER_STREAM = 7919  # separate random stream, so the noise draws are unchanged
# Phase 7: every rollout also draws the linear equations' coefficients from their estimated
# sampling distribution (Ridge covariance stored at fit time), on another separate random stream.
WHATIF_EQUATION_PARAMETER_UNCERTAINTY = True
WHATIF_EQUATION_PARAMETER_STREAM = 7927  # separate from the noise and failure-model streams
WHATIF_SEED = 11
WHATIF_INTERVAL_PERCENTILES = (5.0, 95.0)  # 90% interval
# Non-intervened exogenous variables: "random_walk" (historical one-step changes) or "constant".
# Measured on the 30 benchmark situations: "constant" predicts no-action risk well (mean 0.297 vs true 0.304,
# correlation 0.95); "random_walk" was biased low (0.184), so constant is the default.
WHATIF_EXOGENOUS_MODE = "constant"
# Root cause
ROOT_CAUSE_RISK_THRESHOLD = 0.1  # failure probability within the horizon that counts as high
ROOT_CAUSE_MAX_PATHS = 5
ROOT_CAUSE_MAX_DEPTH = 4
INTEGRATOR_THRESHOLD = 0.98  # self-lag sum at or above this: an accumulator (no steady state)
SYMPTOM_THRESHOLD = 0.1  # |corr with failure soon| for a variable to count as a symptom
# Validation against simulator ground truth
VALIDATION_SCENARIO_CYCLE: tuple[str, ...] = ("heat_wave", "tool_wear", "normal", "overload")
VALIDATION_CHUNK_STEPS = 1500  # steps per scenario before switching to the next one
VALIDATION_TRAINING_STEPS = 60_000  # long enough for about 90 failures (needed for a powered failure model)
VALIDATION_INTERVENTIONS = 20
VALIDATION_SEEDS_PER_INTERVENTION = 8
VALIDATION_SEED = 2026
VALIDATION_RESULTS_PATH = DATA_DIR / "validation_results.json"


@dataclass(frozen=True)
class LeverSettings:
    """Operator behavior for one control lever (illustrative values)."""

    minimum: float
    maximum: float
    jitter_std: float  # size of small random operator adjustments per step
    jitter_persistence: float  # 0..1, how long an adjustment persists (AR(1) coefficient)


@dataclass(frozen=True)
class SimulatorConfig:
    """All coefficients of the simulated spindle. Every value is illustrative."""

    # --- operator behavior ---
    levers: dict[str, LeverSettings] = field(
        default_factory=lambda: {
            "load_pct": LeverSettings(40.0, 100.0, 2.0, 0.6),
            "spindle_speed": LeverSettings(1500.0, 4500.0, 60.0, 0.6),
            "coolant_flow": LeverSettings(8.0, 30.0, 0.8, 0.6),
            "lube_rate": LeverSettings(0.5, 1.5, 0.03, 0.6),
        }
    )
    setpoint_mean_interval: float = 120.0  # steps between setpoint changes (per lever, on average)
    tool_change_limit_range: tuple[float, float] = (60.0, 100.0)  # operator replaces tool at this wear

    # --- ambient environment ---
    ambient_base: float = 30.0
    ambient_daily_amplitude: float = 5.0
    ambient_drift_persistence: float = 0.999  # slow mean-reverting random walk
    ambient_drift_std: float = 0.05
    ambient_sensor_noise: float = 0.02

    # --- motor current: first-order response to mechanical load ---
    current_inertia: float = 0.5
    current_base: float = 4.0  # A, idle current
    current_per_load: float = 0.22  # A per % load
    current_per_rpm: float = 0.004  # A per rpm
    current_process_noise: float = 0.6
    # Sensor noise is kept small relative to process noise on purpose: large reading
    # noise on an autocorrelated variable makes older lags look informative and creates
    # spurious lagged edges for causal discovery (measured in the Phase 1 report).
    current_sensor_noise: float = 0.05

    # --- coolant temperature: Newton cooling toward ambient + heat rise - flow cooling ---
    coolant_inertia: float = 0.7
    coolant_heat_rise: float = 12.0  # deg C above ambient with no flow
    coolant_flow_gain: float = 0.45  # deg C removed per L/min
    coolant_process_noise: float = 0.3
    coolant_sensor_noise: float = 0.03

    # --- bearing temperature: first-order thermal dynamics ---
    bearing_inertia: float = 0.8
    bearing_base_rise: float = 0.0  # deg C
    bearing_per_amp: float = 0.7  # deg C per A of motor current
    bearing_per_rpm: float = 0.004  # deg C per rpm (friction heating)
    bearing_lube_gain: float = 11.0  # deg C removed per unit of lube rate
    bearing_process_noise: float = 0.4
    bearing_sensor_noise: float = 0.05

    # --- vibration (mm/s RMS) ---
    # Vibration summarizes speed, load and wear, the same conditions that drive failure,
    # which is what makes it a strong (but non-causal) predictor: the Correlation Trap.
    # Its process noise sets the trade-off: less noise makes the trap stronger for naive
    # ML but makes vibration harder to separate from tool_wear for causal methods.
    vibration_inertia: float = 0.4
    vibration_base: float = 0.2
    vibration_per_load: float = 0.02
    vibration_per_rpm: float = 0.00075
    vibration_per_wear: float = 0.02
    vibration_process_noise: float = 0.075
    vibration_sensor_noise: float = 0.015

    # --- tool wear (equivalent minutes of cutting) ---
    wear_reference_load: float = 70.0
    wear_reference_rpm: float = 3000.0
    wear_rpm_exponent: float = 1.3
    # Occasional micro-chipping of the cutting edge: a sudden wear jump. Besides being
    # physical, it gives wear random innovations; a purely deterministic accumulator is
    # invisible to conditional-independence tests once its own past is conditioned on.
    wear_chip_probability: float = 0.01  # per running step
    wear_chip_size: float = 8.0  # equivalent minutes added by one chip
    # Wear is read from the controller's load-weighted cutting-time counter, so the
    # reading is nearly exact. Larger noise would hide the tiny per-step increments.
    wear_sensor_noise: float = 0.005

    # --- failure hazard: sigmoid(a*(T - T0) + b*(W - W0) + c) ---
    failures_enabled: bool = True
    hazard_temp_coef: float = 0.25
    hazard_temp_threshold: float = 80.0
    hazard_wear_coef: float = 0.07
    hazard_wear_threshold: float = 120.0
    hazard_intercept: float = 2.0
    failure_downtime_steps: int = 12  # machine stopped this long after a failure

    # --- faults (change the causal structure) ---
    clog_flow_effect_factor: float = 0.2  # coolant flow keeps 20% of its cooling effect
    lube_leak_effective_rate: float = 0.3  # lube reaching the bearing during a leak (constant)
    bearing_damage_heat_factor: float = 1.6  # extra heating per amp with a damaged bearing


DEFAULT_CONFIG = SimulatorConfig()

# Scenario seeds (each scenario is reproducible).
SCENARIO_SEEDS: dict[str, int] = {
    "normal": 101,
    "overload": 202,
    "cooling_failure": 303,
    "heat_wave": 404,
    "tool_wear": 505,
}


# ---------------------------------------------------------------------------
# Intelligence layer (Phase 3). All costs are ILLUSTRATIVE "cost units", not money.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LeverCost:
    """Cost model for changing one control lever (illustrative)."""

    max_change_pct: float  # largest change allowed in one action, percent of the current value
    cost_per_pct: float  # cost units per percent of change
    side_effect_increase: str  # what an increase costs the shop
    side_effect_decrease: str  # what a decrease costs the shop


LEVER_COSTS: dict[str, LeverCost] = {
    "coolant_flow": LeverCost(30.0, 0.05, "pump energy up {pct:.0f}%", "less cooling margin"),
    "lube_rate": LeverCost(30.0, 0.08, "lubricant use up {pct:.0f}%", "less lubrication margin"),
    "spindle_speed": LeverCost(30.0, 0.5, "faster cycle, more heat", "cycle time up about {pct:.0f}%"),
    "load_pct": LeverCost(30.0, 1.0, "more output per pass, more heat", "throughput down {pct:.0f}%"),
}
# Maintenance actions the optimizer may also consider (do-interventions on a sensor state).
TOOL_CHANGE_COST = 8.0  # cost units (new tool plus a short stop)
TOOL_CHANGE_SIDE_EFFECT = "machine paused briefly for a tool change"
VIBRATION_DAMPING_COST = 3.0  # cost units for the baseline's "damp vibration" action

# Optimizer
OPTIMIZER_TARGET_RISK = 0.10  # failure probability within the horizon to get below
OPTIMIZER_SINGLE_STEP_PCT = 2.0  # single-lever grid: -30% .. +30% in 2% steps
OPTIMIZER_PAIR_STEP_PCT = 5.0  # lever-pair grid: 5% steps
OPTIMIZER_SEARCH_ROLLOUTS = 100  # rollouts per candidate during the search
OPTIMIZER_FINAL_ROLLOUTS = 200  # rollouts for re-evaluating the top candidates
OPTIMIZER_TOP_K = 5
OPTIMIZER_SEED = 21
OPTIMIZER_FINAL_SEED = 22  # finalists are re-checked with independent noise (avoids the winner's curse)
# The search aims below target * margin: picking the cheapest of ~900 noisy estimates that pass a
# threshold favours optimistic estimates; the margin absorbs that (success is still judged at the target).
OPTIMIZER_PLANNING_MARGIN = 0.8
# How an option qualifies as reaching the target:
#   "confidence": at least OPTIMIZER_REQUIRED_CONFIDENCE of its rollouts end at or below the target risk;
#   "margin": its mean predicted risk is at or below target * OPTIMIZER_PLANNING_MARGIN (the Phase 3 rule).
# Phase 7 kept "margin" because the confidence rule reached the target less often in the benchmark; the measured
# comparison is in data/selection_rule_comparison.json (scripts/compare_selection_rules.py) and docs/phase_7_report.md.
OPTIMIZER_SELECTION_RULE = "margin"
OPTIMIZER_SELECTION_RULES = ("confidence", "margin")
OPTIMIZER_REQUIRED_CONFIDENCE = 0.8  # chosen before any benchmark run; not tuned on the benchmark cases
INEFFECTIVE_RISK_REDUCTION = 0.01  # best risk reduction below this: the lever is "ineffective"
# "Act by" (Phase 7, task C2): the recommended action is re-evaluated started this many steps later, then twice
# as many, and so on up to the horizon; the deadline is the last start that still meets the target.
ACT_BY_STEP_DELAY = 3

# Baseline (standard ML, for the Correlation Trap)
BASELINE_HORIZON = 30  # predict failure within the next N steps
BASELINE_N_ESTIMATORS = 200
BASELINE_MAX_DEPTH = 3
BASELINE_LEARNING_RATE = 0.1
BASELINE_SEED = 0
BASELINE_TEST_FRACTION = 0.2  # chronological final share used for accuracy metrics
BASELINE_DEFAULT_MAGNITUDE_PCT = 20.0  # used when CausalTwin recommends no lever change
# The three predictive baselines compared with CausalTwin (see intelligence/baseline.py).
# B1 is the original naive rule, kept so nothing is hidden; B3 is the strongest and the main comparison.
BASELINE_METHOD_LABELS: dict[str, str] = {
    "naive_shap": "B1: naive SHAP",
    "actionable_shap": "B2: actionable SHAP",
    "counterfactual": "B3: predict-then-optimize",
}
MAIN_BASELINE = "counterfactual"
# Features B2 may blame: the four levers, plus tool wear (acted on with a tool change).
BASELINE_ACTIONABLE_FEATURES: tuple[str, ...] = (*LEVER_NAMES, "tool_wear")

# Benchmark
BENCHMARK_SITUATIONS_PER_SCENARIO = 6  # 5 scenarios x 6 = 30 situations
BENCHMARK_SEED_BASE = 7000
BENCHMARK_SEEDS_PER_SITUATION = 8  # simulator futures averaged per situation
BENCHMARK_HAZARD_SCREEN = 0.002  # cheap screen on the instantaneous true hazard
BENCHMARK_MIN_TRUE_RISK = 0.15  # a situation is "high risk" if true risk within the horizon >= this
BENCHMARK_MIN_GAP_STEPS = 400  # spacing between situations taken from one run
BENCHMARK_MAX_STEPS_PER_RUN = 20_000
BENCHMARK_RESULTS_PATH = DATA_DIR / "benchmark_results.json"
# An action made things worse than doing nothing if its true risk exceeds the no-action risk by more than this.
BENCHMARK_WORSE_MARGIN = 0.01

# Drift detection (CUSUM on standardized one-step-ahead errors)
DRIFT_CUSUM_K = 0.5  # allowance, in standard deviations
DRIFT_CUSUM_H = 10.0  # alarm threshold
DRIFT_Z_CLIP = 3.0  # winsorize errors so single outliers (for example tool chips) cannot trigger alone
DRIFT_REDISCOVERY_WINDOW = 600  # post-change steps collected before re-discovery
DRIFT_BOOTSTRAP_RESAMPLES = 20
DRIFT_MIN_RELATIVE_CHANGE = 0.3  # coefficient change must also be at least 30% to be reported
DRIFT_FAULT_STEP = 3000  # drift tests: fault injected after this many normal steps

# Live loop and API
LIVE_SEED = 4242
LIVE_STEPS_PER_SECOND = 5.0
# Shortest pause between two live steps, so a slow step never starves WebSockets and requests.
LIVE_MIN_PAUSE_SECONDS = 0.02
LIVE_RISK_ROLLOUTS = 50  # rollouts for the per-step twin risk estimate
LIVE_ROOT_CAUSE_EVERY = 50  # steps between root-cause refreshes
LIVE_TRUTH_EVERY = 10  # steps between ground-truth risk computations (validation channel)
LIVE_TRUTH_SEEDS = 4
LIVE_BUFFER_ROWS = 5000
LIVE_RISK_HISTORY_POINTS = 600  # recent risk estimates kept for the frontend risk chart
LIVE_MAX_FRAMES_PER_SECOND = 10.0
LIVE_LOG_FLUSH_SECONDS = 0.5
WEBSOCKET_QUEUE_SIZE = 500
DEMO_SEED = 777
MODEL_CACHE_PATH = DATA_DIR / "model_cache.pkl"
CORS_ORIGINS_ENV = "CAUSALTWIN_CORS_ORIGINS"  # comma-separated list
AUTOSTART_ENV = "CAUSALTWIN_AUTOSTART"  # "0" keeps the live loop paused at start-up

# Performance budgets (no step may take more than about 10 s on a laptop CPU), keyed by activity-log
# step name (milliseconds).
# The console's pipeline tracker compares measured durations against these.
PERFORMANCE_BUDGETS_MS: dict[str, float] = {
    "simulate": 2000.0,  # 20,000 steps
    "discovery": 3000.0,
    "fit_model": 1000.0,
    "what_if": 200.0,
    "recommend": 1000.0,
    "baseline_fit": 10000.0,
    "benchmark": 60000.0,
}
DRIFT_RESULTS_PATH = DATA_DIR / "drift_results.json"

# Activity log buffers (in memory). Routine entries are the live loop's per-step risk
# estimates; they get their own buffer so they cannot push other entries out.
ACTIVITY_LOG_MAX_ENTRIES = 5000
ACTIVITY_LOG_MAX_ROUTINE_ENTRIES = 500

# ---------------------------------------------------------------------------
# Deployment and API safety (Phase 5)
# ---------------------------------------------------------------------------
# Environment variables read at start-up (documented in backend/.env.example).
CORS_ORIGIN_REGEX_ENV = "CAUSALTWIN_CORS_ORIGIN_REGEX"  # for example https://.*\.vercel\.app
DISCOVERY_JOBS_ENV = "CAUSALTWIN_DISCOVERY_JOBS"  # discovery worker processes; 1 saves memory on small servers
ALLOW_BENCHMARK_RUN_ENV = "CAUSALTWIN_ALLOW_BENCHMARK_RUN"  # "0" disables POST /benchmark/run (public demos)
# "Ask the Twin" (Phase 7, task C3): an optional language model (Groq, OpenAI-compatible chat API) that answers
# only by calling the twin's own functions. Without both environment variables it is off, and template answers
# built from the same functions are used instead; nothing is then sent anywhere.
ASSISTANT_API_KEY_ENV = "GROQ_API_KEY"
ASSISTANT_MODEL_ENV = "CAUSALTWIN_ASSISTANT_MODEL"  # a Groq model that supports tool calls
ASSISTANT_API_URL = "https://api.groq.com/openai/v1/chat/completions"
ASSISTANT_TIMEOUT_SECONDS = 20.0
ASSISTANT_MAX_TOOL_ROUNDS = 4  # model turns that may call tools before it must answer
ASSISTANT_MAX_QUESTION_CHARS = 500
ASSISTANT_SESSION_REQUESTS_PER_MINUTE = 6
ASSISTANT_GLOBAL_REQUESTS_PER_MINUTE = 30
DEFAULT_CORS_ORIGINS = "http://localhost:3000"
# Where the live data comes from (see causaltwin/connectors/): "simulator" (default), "replay" or "mtconnect".
DATA_SOURCE_ENV = "CAUSALTWIN_DATA_SOURCE"
REPLAY_PATH_ENV = "CAUSALTWIN_REPLAY_PATH"  # CSV to replay
REPLAY_SIMULATED_ENV = "CAUSALTWIN_REPLAY_SIMULATED"  # "1" if the replayed log is itself simulated
MTCONNECT_URL_ENV = "CAUSALTWIN_MTCONNECT_URL"  # for example http://agent.local:5000
TAG_MAP_ENV = "CAUSALTWIN_TAG_MAP"  # JSON {model variable: data item id or CSV column}
DATA_SOURCES: tuple[str, ...] = ("simulator", "replay", "mtconnect")

# Heavy requests (what-if, root cause, recommendation, BYOD, multi-step) run in worker threads.
MAX_CONCURRENT_HEAVY_REQUESTS = 2  # more at once get "busy, retry" (503) instead of queueing up
HEAVY_REQUEST_TIMEOUT_SECONDS = 30.0  # then 504; the computation itself cannot be interrupted
BYOD_REQUEST_TIMEOUT_SECONDS = 120.0
SIM_STEP_MAX = 5000  # largest "step N" request

# Input limits for POST /whatif.
WHATIF_MAX_HORIZON = 120  # steps (20 minutes)
WHATIF_MIN_ROLLOUTS = 10
WHATIF_MAX_ROLLOUTS = 1000
WHATIF_MAX_INTERVENTIONS = 8
WHATIF_PERCENT_LIMITS = (-90.0, 300.0)  # allowed "percent" change of a variable
WHATIF_MAX_NOISE_SCALE = 10.0

# Bring Your Own Data upload limits.
BYOD_MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
BYOD_MAX_ROWS = 50_000
BYOD_MAX_COLUMNS = 40

# ---------------------------------------------------------------------------
# AI4I 2020 check (third-party dataset with documented failure rules; see intelligence/ai4i.py)
# ---------------------------------------------------------------------------
AI4I_DATA_PATH = DATA_DIR / "external" / "ai4i2020.csv"
AI4I_RESULTS_PATH = DATA_DIR / "ai4i_results.json"
# Documented rules of the dataset (they reproduce its failure labels exactly).
AI4I_HDF_TEMPERATURE_DIFFERENCE_K = 8.6
AI4I_HDF_SPEED_RPM = 1380.0
AI4I_PWF_POWER_RANGE_W = (3500.0, 9000.0)
AI4I_OSF_LIMITS = {"L": 11000.0, "M": 12000.0, "H": 13000.0}  # tool wear x torque, min*Nm
AI4I_TWF_MIN_WEAR = 198.0  # lowest wear at which a tool-wear failure occurs in the data
# The search: failure probability target, lever steps, illustrative costs.
AI4I_TARGET_PROBABILITY = 0.05
AI4I_CHANGE_STEPS_PCT = (-50, -40, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30, 40, 50)
AI4I_COST_PER_PCT = 0.1
AI4I_TOOL_CHANGE_COST = 3.0

# ---------------------------------------------------------------------------
# Per-viewer live simulations (sessions)
# ---------------------------------------------------------------------------
# Each browser tab sends a random id; each id gets its own live simulation, demo and message
# stream, so one viewer's Reset, fault or demo does not change what another viewer sees.
SESSION_HEADER = "X-CausalTwin-Session"
SESSION_QUERY_PARAMETER = "session"  # used where a header cannot be sent (WebSocket, download links)
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
SHARED_SESSION_ID = "shared"  # requests without a valid id (curl, health checks) use this simulation
MAX_SESSIONS_ENV = "CAUSALTWIN_MAX_SESSIONS"  # private simulations at once; "0" makes every viewer share one
# Measured on the development laptop: one live simulation needs about 36 ms of CPU per step and about
# 10 MB, and all of them share one Python process. Watched at the same time, each ran at about 4.9 steps
# per second alone, 4.7 to 4.9 with two and 2.9 with four (target 5); unwatched ones do not step.
DEFAULT_MAX_SESSIONS = 4
SESSION_IDLE_SECONDS = 600.0  # a private simulation without a viewer for this long is deleted
SESSION_EVICT_AFTER_SECONDS = 30.0  # when all slots are taken, one unwatched this long may be replaced
SESSION_JANITOR_SECONDS = 30.0  # how often idle simulations are looked for

# ---------------------------------------------------------------------------
# Second domain (Phase 7, task C5): a simulated cloud service with a known causal graph
# ---------------------------------------------------------------------------
# The same engine, optimizer and UI run on either domain; each viewer's session picks one.
DOMAIN_NAMES: tuple[str, ...] = ("cnc", "cloud")
DEFAULT_DOMAIN = "cnc"
CLOUD_LEVER_NAMES: tuple[str, ...] = ("cache_hit_rate", "replica_count")
CLOUD_ENVIRONMENT_NAMES: tuple[str, ...] = ("request_rate",)
CLOUD_INTERNAL_SENSOR_NAMES: tuple[str, ...] = ("cpu_util", "queue_depth", "latency_ms", "error_rate", "log_volume")
CLOUD_MEASURED_VARIABLES: tuple[str, ...] = CLOUD_ENVIRONMENT_NAMES + CLOUD_LEVER_NAMES + CLOUD_INTERNAL_SENSOR_NAMES
CLOUD_VARIABLE_INFO: dict[str, dict[str, object]] = {
    "request_rate": {"type": "environment", "unit": "requests/s", "normal_range": (600.0, 1400.0)},
    "cache_hit_rate": {"type": "control", "unit": "%", "normal_range": (50.0, 95.0)},
    "replica_count": {"type": "control", "unit": "replicas", "normal_range": (4.0, 16.0)},
    "cpu_util": {"type": "sensor", "unit": "%", "normal_range": (20.0, 75.0)},
    "queue_depth": {"type": "sensor", "unit": "requests", "normal_range": None},
    "latency_ms": {"type": "sensor", "unit": "ms (p95)", "normal_range": (0.0, 200.0)},
    "error_rate": {"type": "sensor", "unit": "%", "normal_range": (0.0, 1.5)},
    "log_volume": {"type": "sensor", "unit": "lines/s", "normal_range": None},
    "failure": {"type": "outcome", "unit": "0/1 (outage)", "normal_range": None},
}
CLOUD_PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "request_rate": (0.0, 5000.0),
    "cache_hit_rate": (0.0, 99.0),
    "replica_count": (1.0, 32.0),
    "cpu_util": (0.0, 100.0),
    "queue_depth": (0.0, 1000.0),
    "latency_ms": (0.0, 5000.0),
    "error_rate": (0.0, 100.0),
    "log_volume": (0.0, 100_000.0),
}
CLOUD_FAULT_NAMES: tuple[str, ...] = ("cache_node_loss", "noisy_neighbor")


@dataclass(frozen=True)
class CloudSimulatorConfig:
    """All coefficients of the simulated cloud service. Every value is illustrative.

    Each variable moves part of the way toward a linear target of its causes' previous values
    (first-order dynamics, as in the spindle), so every effect acts with a lag of 1 or 2 steps.
    Replica count is a continuous capacity value (fractional replicas stand for weighted capacity).
    """

    # --- operator (on-call engineer or autoscaler) behavior ---
    levers: dict[str, LeverSettings] = field(
        default_factory=lambda: {
            "cache_hit_rate": LeverSettings(50.0, 95.0, 0.8, 0.6),
            "replica_count": LeverSettings(4.0, 16.0, 0.15, 0.6),
        }
    )
    setpoint_mean_interval: float = 120.0  # steps between setpoint changes (per lever, on average)

    # --- traffic (environment): daily cycle, slow drift and bursts ---
    request_base: float = 1000.0  # requests per second
    request_daily_amplitude: float = 150.0
    request_drift_persistence: float = 0.995
    request_drift_std: float = 6.0
    request_burst_std: float = 25.0  # independent burst noise per step
    request_sensor_noise: float = 1.0

    # --- CPU utilisation: traffic not served by the cache, spread over the replicas ---
    cpu_inertia: float = 0.6
    cpu_base: float = 85.0  # %
    cpu_per_request: float = 0.04  # % per request/s
    cpu_per_cache: float = 0.5  # % removed per % of cache hit rate
    cpu_per_replica: float = 3.0  # % removed per replica (acts after 2 steps: new replicas warm up)
    cpu_process_noise: float = 1.0
    cpu_sensor_noise: float = 0.05

    # --- queue depth: requests waiting grows with CPU utilisation ---
    queue_inertia: float = 0.5
    queue_base: float = -10.0
    queue_per_cpu: float = 0.8  # requests per % CPU
    queue_process_noise: float = 1.0
    queue_sensor_noise: float = 0.05

    # --- p95 latency: base latency plus the time spent queueing ---
    latency_inertia: float = 0.5
    latency_base: float = 40.0  # ms
    latency_per_queue: float = 3.0  # ms per queued request
    latency_process_noise: float = 3.0
    latency_sensor_noise: float = 0.2

    # --- error rate: timeouts grow with latency ---
    error_inertia: float = 0.5
    error_base: float = -0.6  # %
    error_per_latency: float = 0.01  # % per ms
    # Independent error sources (failing dependencies, bad releases). At 0.05 the error rate was almost a
    # lagged copy of latency, and its effect on outages could not be told apart from the collinear mediators
    # (found on 2 of 5 tuning seeds; see the Phase 7 report, task C5).
    error_process_noise: float = 0.12
    error_sensor_noise: float = 0.002

    # --- log volume: the symptom. Driven by traffic and errors, it causes nothing ---
    log_inertia: float = 0.5
    log_base: float = 200.0  # lines per second
    log_per_request: float = 0.5
    log_per_error: float = 400.0  # lines per second per % error rate
    log_process_noise: float = 20.0
    log_sensor_noise: float = 1.0

    # --- outage hazard: sigmoid(a * (error_rate - E0) + c), uses only the error rate ---
    failures_enabled: bool = True
    hazard_error_coef: float = 5.0
    hazard_error_threshold: float = 2.0
    hazard_intercept: float = -2.5
    outage_downtime_steps: int = 12  # the service restarts for this long after an outage

    # --- faults (change the causal structure) ---
    cache_loss_effect_factor: float = 0.2  # after losing cache nodes the hit rate keeps 20% of its effect
    noisy_neighbor_cpu_factor: float = 1.5  # CPU per request with a noisy neighbour on the hosts


CLOUD_DEFAULT_CONFIG = CloudSimulatorConfig()
CLOUD_DEFAULT_N_STEPS = 6000
# Scenario shaping (illustrative); progress runs from 0 to 1 over a scenario run.
CLOUD_NORMAL_COMFORT_RANGES: dict[str, tuple[float, float]] = {
    "cache_hit_rate": (70.0, 95.0),
    "replica_count": (8.0, 16.0),
}
CLOUD_SPIKE_START, CLOUD_SPIKE_PEAK, CLOUD_SPIKE_END = 0.25, 0.45, 0.9
CLOUD_SPIKE_EXTRA_REQUESTS = 500.0  # requests/s added at the peak of a traffic spike
CLOUD_UNDER_PROVISIONED_FINAL_MAX_REPLICAS = 5.0  # replica ceiling at the end of the run
CLOUD_UNDER_PROVISIONED_FINAL_EXTRA_REQUESTS = 300.0  # traffic keeps growing while capacity shrinks
CLOUD_CACHE_DEGRADATION_FINAL_MAX_HIT = 70.0  # cache hit rate ceiling at the end of the run
CLOUD_CACHE_LOSS_PROGRESS = 0.5  # cache nodes are lost halfway through the cache_degradation run
CLOUD_SCENARIO_SEEDS: dict[str, int] = {
    "normal": 1101,
    "traffic_spike": 1202,
    "under_provisioned": 1303,
    "cache_degradation": 1404,
}
# Optimizer costs (illustrative cost units, not money).
CLOUD_LEVER_COSTS: dict[str, LeverCost] = {
    "cache_hit_rate": LeverCost(30.0, 0.15, "cache memory up about {pct:.0f}%", "more requests reach the backend"),
    "replica_count": LeverCost(30.0, 0.3, "compute cost up about {pct:.0f}%", "less spare capacity"),
}
# Training data: one continuous run cycling these scenarios (the fault scenario is not in training).
CLOUD_TRAINING_CYCLE: tuple[str, ...] = ("traffic_spike", "normal", "under_provisioned")
CLOUD_TRAINING_CHUNK_STEPS = 1500
CLOUD_TRAINING_STEPS = 60_000
CLOUD_TRAINING_SEED = 3101
# The simulator constants above were checked only on this seed (failure counts, risk spread),
# never on the training or benchmark seeds.
CLOUD_TUNING_SEED = 3901
CLOUD_MODEL_CACHE_PATH = DATA_DIR / "cloud_model_cache.pkl"
# The smaller benchmark: high-risk moments in the three stressed scenarios, judged by the simulator.
CLOUD_BENCHMARK_SCENARIOS: tuple[str, ...] = ("traffic_spike", "under_provisioned", "cache_degradation")
CLOUD_BENCHMARK_SITUATIONS_PER_SCENARIO = 4
CLOUD_BENCHMARK_SEED_BASE = 9100
CLOUD_BENCHMARK_MAX_STEPS_PER_RUN = 12_000
CLOUD_RESULTS_PATH = DATA_DIR / "cloud_results.json"
