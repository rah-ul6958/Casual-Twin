"""Application state shared by all routes: trained models, sessions, jobs and limits.

Each viewer has its own live simulation (a session, see sessions.py). What is global stays
here: the trained models, the runtime settings, the limit on heavy computations, and the
benchmark job. `live`, `demo`, `hub` and `demo_lock` point at the shared session, which is
what requests without a session id (scripts, health checks, tests) use.

Trained models exist per domain (Phase 7, task C5): the spindle's are passed in at start-up; the
cloud service's are loaded from their cache (or trained) the first time a viewer switches to it.
"""

import asyncio
import threading
from typing import Any

from causaltwin.api.assistant import ChatClient, RateLimiter, client_from_environment
from causaltwin.api.hub import StreamHub
from causaltwin.api.live import DemoScript, LiveLoop
from causaltwin.api.runtime import RuntimeSettings
from causaltwin.api.sessions import Session, SessionManager
from causaltwin.config import MAX_CONCURRENT_HEAVY_REQUESTS
from causaltwin.domains import CNC_DOMAIN, get_domain
from causaltwin.engine.natural_experiments import (
    PairMeasurement,
    SetpointChanges,
    find_setpoint_changes,
    measure_lever_effects,
)
from causaltwin.engine.twin import CausalTwinEngine
from causaltwin.intelligence.cloud_twin import train_cloud_models
from causaltwin.intelligence.training import TrainedModels


class AppState:
    """Everything the API needs at runtime."""

    def __init__(self, models: TrainedModels, runtime: RuntimeSettings | None = None) -> None:
        """Create the session manager (with the paused shared session)."""
        self.models = models  # the spindle's (the default domain)
        self._domain_models: dict[str, TrainedModels] = {CNC_DOMAIN.name: models}
        self._domain_models_lock = threading.Lock()  # a domain's models are loaded or trained only once
        self.runtime = runtime or RuntimeSettings.from_environment()
        # At most this many heavy computations run at once, over all sessions; more get a "busy" answer.
        self.heavy_slots = asyncio.Semaphore(MAX_CONCURRENT_HEAVY_REQUESTS)
        self.sessions = SessionManager(models, self.runtime)
        self.benchmark_running = False
        self.benchmark_progress: dict[str, Any] = {}
        self.last_benchmark_run: dict[str, Any] | None = None
        self.byod_engine: CausalTwinEngine | None = None
        self.requests_served = 0
        # "Ask the Twin": the language model client (None without GROQ_API_KEY and a model) and its rate limit.
        self.assistant_client: ChatClient | None = client_from_environment()
        self.assistant_limits = RateLimiter()
        # Natural experiments on each domain's training history, measured once (they do not depend on the graph).
        self._lever_effects: dict[str, tuple[dict[tuple[str, str], PairMeasurement], SetpointChanges]] = {}

    def models_for(self, domain: str) -> TrainedModels:
        """A domain's trained models; the cloud service's are loaded (or trained) on first use."""
        spec = get_domain(domain)
        with self._domain_models_lock:
            if spec.name not in self._domain_models:
                self._domain_models[spec.name] = train_cloud_models()
            return self._domain_models[spec.name]

    def lever_effects(
        self, domain: str = CNC_DOMAIN.name
    ) -> tuple[dict[tuple[str, str], PairMeasurement], SetpointChanges]:
        """The event study of every lever on every sensor over a domain's training history (cached)."""
        if domain not in self._lever_effects:
            models = self.models_for(domain)
            data = models.training_data
            window = models.engine.window
            roles = window.roles if window is not None else {}
            levers = [name for name, role in roles.items() if role == "control" and name in data]
            sensors = [name for name, role in roles.items() if role == "sensor" and name in data]
            changes = find_setpoint_changes(data, levers)
            self._lever_effects[domain] = (measure_lever_effects(data, levers, sensors, changes), changes)
        return self._lever_effects[domain]

    @property
    def live(self) -> LiveLoop:
        """The shared session's live loop."""
        return self.sessions.shared.live

    @property
    def demo(self) -> DemoScript:
        """The shared session's guided demo."""
        return self.sessions.shared.demo

    @property
    def hub(self) -> StreamHub:
        """The shared session's message hub."""
        return self.sessions.shared.hub

    @property
    def demo_lock(self) -> asyncio.Lock:
        """The shared session's demo lock."""
        return self.sessions.shared.demo_lock

    def status(self, session: Session | None = None, requested_session: str | None = None) -> dict[str, Any]:
        """Live status of a session (the shared one by default) for responses."""
        session = session or self.sessions.shared
        live = session.live
        simulator = live.simulator
        source = live.source_info
        return {
            "running": live.running,
            "run_id": live.run_id,
            "step": live.step_count,
            "steps_per_second": live.steps_per_second,
            "scenario": live.scenario,
            "active_faults": [] if simulator is None else sorted(simulator.active_faults),
            "interventions": {} if simulator is None else dict(simulator.interventions),
            "data_source": source.as_dict(),
            "simulated": source.simulated_data,
            "drift_state": live.drift.state,
            "domain": live.domain.name,
            "session": self.sessions.describe(session, requested_session),
        }
