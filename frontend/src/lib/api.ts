/** The one typed client for the CausalTwin backend API. */

import {
  API_URL,
  BUSY_RETRY_ATTEMPTS,
  BUSY_RETRY_DELAY_MS,
  DEMO_TIMEOUT_MS,
  DOMAIN_TIMEOUT_MS,
  REQUEST_TIMEOUT_MS,
  UPLOAD_TIMEOUT_MS,
} from "@/lib/config";
import { SESSION_HEADER, sessionId, withSession } from "@/lib/session";
import type {
  ActionResponse,
  AppConfig,
  BenchmarkResults,
  ByodResponse,
  CloudResults,
  DomainsResponse,
  InterventionalEvidenceResponse,
  DoseResponseResponse,
  AssistantAnswer,
  AssistantStatus,
  FailureModelKind,
  ColumnQuality,
  DemoBeatResult,
  DriftResults,
  EdgeEvidence,
  GraphResponse,
  GraphVersion,
  HealthResponse,
  Intervention,
  LiveAlert,
  LiveEvent,
  LogEntry,
  Metrics,
  ModelCardsResponse,
  RecommendResponse,
  RiskHistoryResponse,
  RootCauseResponse,
  SensorRow,
  TrueGraph,
  ValidationResults,
  WhatIfResponse,
} from "@/lib/types";

/** An API error with the HTTP status and the backend's explanation. */
export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/**
 * Fetch JSON from the backend. Network failures and requests slower than `timeoutMs` become
 * an ApiError with a plain-English message, so every panel can show it with a Retry button.
 * Every request carries the tab's session id, so it acts on this tab's own live simulation.
 *
 * The server answers 503 only when its heavy computations are all busy, before it starts any work, so such a
 * request is retried a few times after a short wait (a page that asks for three analyses at once, like the
 * Advisor, would otherwise show "busy" in one of its panels).
 */
async function request<T>(path: string, init?: RequestInit, timeoutMs = REQUEST_TIMEOUT_MS): Promise<T> {
  for (let attempt = 1; ; attempt += 1) {
    try {
      return await requestOnce<T>(path, init, timeoutMs);
    } catch (error) {
      if (!(error instanceof ApiError) || error.status !== 503 || attempt >= BUSY_RETRY_ATTEMPTS) throw error;
      await new Promise((resolve) => setTimeout(resolve, BUSY_RETRY_DELAY_MS * attempt));
    }
  }
}

/** One attempt of request(). */
async function requestOnce<T>(path: string, init?: RequestInit, timeoutMs = REQUEST_TIMEOUT_MS): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const headers = new Headers(init?.headers);
  const session = sessionId();
  if (session) headers.set(SESSION_HEADER, session);
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init, headers, signal: controller.signal });
  } catch {
    if (controller.signal.aborted) {
      throw new ApiError(0, `The backend did not answer within ${Math.round(timeoutMs / 1000)} s. It may be waking up (about a minute on a free server) or busy; this panel reloads by itself when the server is back, or press Retry.`);
    }
    throw new ApiError(0, `Cannot reach the CausalTwin backend at ${API_URL}. Is it running?`);
  } finally {
    clearTimeout(timer);
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep the status text */
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

/** POST a JSON body (or nothing) and parse the JSON answer. */
function post<T>(path: string, body?: unknown, timeoutMs = REQUEST_TIMEOUT_MS): Promise<T> {
  return request<T>(
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    },
    timeoutMs,
  );
}

export type SimAction = "pause" | "resume" | "speed" | "step" | "reset" | "release";

export const api = {
  health: () => request<HealthResponse>("/health"),
  config: () => request<AppConfig>("/config"),
  graph: () => request<GraphResponse>("/graph"),
  correlationGraph: () => request<GraphResponse>("/graph/correlation"),
  graphHistory: () => request<{ versions: GraphVersion[] }>("/graph/history"),
  interventionalEvidence: () => request<InterventionalEvidenceResponse>("/graph/interventional-evidence"),
  doseResponse: () => request<DoseResponseResponse>("/dose-response"),
  assistantStatus: () => request<AssistantStatus>("/assistant/status"),
  askTwin: (question: string) => post<AssistantAnswer>("/assistant/ask", { question }),
  edgeEvidence: (cause: string, effect: string) =>
    request<EdgeEvidence>(`/graph/edge/${encodeURIComponent(cause)}/${encodeURIComponent(effect)}`),
  whatIf: (interventions: Intervention[]) => post<WhatIfResponse>("/whatif", { interventions }),
  rootCause: () => request<RootCauseResponse>("/root-cause"),
  recommend: (target?: number) => request<RecommendResponse>(`/recommend${target ? `?target=${target}` : ""}`),
  apply: () => post<ActionResponse>("/apply"),
  injectFault: (fault: string) => post<ActionResponse>("/inject-fault", { fault }),
  clearFault: (fault: string) => post<ActionResponse>("/clear-fault", { fault }),
  scenario: (scenario: string) => post<ActionResponse>("/scenario", { scenario }),
  simControl: (action: SimAction, value?: number) => post<ActionResponse>("/sim/control", { action, value }),
  demoStart: () => post<DemoBeatResult>("/demo/start", undefined, DEMO_TIMEOUT_MS),
  demoNext: () => post<DemoBeatResult>("/demo/next", undefined, DEMO_TIMEOUT_MS),
  benchmark: () => request<BenchmarkResults>("/benchmark"),
  /** The simulated domains (the CNC spindle and the cloud service) and which one this session shows. */
  domains: () => request<DomainsResponse>("/domains"),
  /** Switch this session to another domain; the first switch to the cloud service may train its models. */
  setDomain: (domain: string) => post<ActionResponse>("/domain", { domain }, DOMAIN_TIMEOUT_MS),
  cloudResults: () => request<CloudResults>("/cloud-results"),
  benchmarkRun: () => post<{ started: boolean; quick: boolean }>("/benchmark/run"),
  validation: () => request<ValidationResults>("/validation"),
  trueGraph: () => request<TrueGraph>("/validation/true-graph"),
  driftResults: () => request<DriftResults>("/drift-results"),
  modelCards: () => request<ModelCardsResponse>("/model-cards"),
  metrics: () => request<Metrics>("/metrics"),
  /** `routine`: include, exclude, or return only the live loop's per-step risk estimates. */
  logs: (limit = 300, routine: "include" | "exclude" | "only" = "include") =>
    request<LogEntry[]>(`/logs?limit=${limit}&routine=${routine}`),
  riskHistory: (limit = 300) => request<RiskHistoryResponse>(`/risk/history?limit=${limit}`),
  events: (limit = 300) => request<{ simulated: boolean; events: LiveEvent[] }>(`/events?limit=${limit}`),
  alerts: (limit = 100) => request<{ alerts: LiveAlert[] }>(`/alerts?limit=${limit}`),
  dataRecent: (n = 300) => request<{ simulated: boolean; rows: SensorRow[] }>(`/data/recent?n=${n}`),
  dataQuality: () => request<{ simulated: boolean; rows: number; columns: ColumnQuality[] }>("/data/quality"),
  /** A plain link cannot send headers, so the session id goes in the query string. */
  exportUrl: () => withSession(`${API_URL}/data/export`),
  /** Download link of an incident report (the session id goes in the query string, as for the CSV export). */
  incidentReportUrl: (alertId: number, format: "md" | "pdf") => withSession(`${API_URL}/incident-report?alert=${alertId}&format=${format}`),
  byodUpload: (file: File, roles: Record<string, string>, timeColumn?: string, failureModel: FailureModelKind = "linear") => {
    const form = new FormData();
    form.append("file", file);
    form.append("roles", JSON.stringify(roles));
    if (timeColumn) form.append("time_column", timeColumn);
    form.append("failure_model", failureModel);
    return request<ByodResponse>("/byod/upload", { method: "POST", body: form }, UPLOAD_TIMEOUT_MS);
  },
};
