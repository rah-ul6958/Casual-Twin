"use client";

/** Intervention Advisor: recommendation, baseline contrast, root cause, full search table, apply and verify. */

import { useVirtualizer } from "@tanstack/react-virtual";
import { motion, useReducedMotion } from "framer-motion";
import { ArrowRight, ArrowUpDown, ChevronDown, CircleCheck, Lightbulb, RefreshCw, ShieldCheck, Sparkles, Timer, TriangleAlert } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { Bar, BarChart, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { PageHeader } from "@/components/common/page-header";
import { Takeaway } from "@/components/common/takeaway";
import { Panel } from "@/components/common/panel";
import { DoseResponseCurves } from "@/components/charts/dose-response";
import { BelowTargetFold, isBelowTarget } from "@/components/common/below-target";
import { EmptyState, ErrorState, LoadingOrError, PanelSkeleton } from "@/components/common/states";
import { ConfidenceBar, DataSourceBadge, GroundTruthBadge, HowComputed, InfoTip, TimingChip } from "@/components/transparency/transparency";
import { Button } from "@/components/ui/button";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { api } from "@/lib/api";
import { formatNumber, formatPercent, formatPoints, formatSigned, humanize } from "@/lib/format";
import { useDataSource } from "@/lib/data-source";
import { useLiveStore } from "@/lib/store";
import type { BaselineAction, BaselineMethod, CandidateResult, Recommendation, RiskEstimate, RootCausePath } from "@/lib/types";
import { useApi } from "@/lib/use-api";
import { cn } from "@/lib/utils";

function RiskBar({ label, risk, target, tone }: { label: string; risk: RiskEstimate; target: number; tone: "before" | "after" }) {
  const scale = (value: number) => `${Math.min(100, Math.sqrt(value) * 100)}%`;
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs">
        <span className="text-muted-foreground">{label}</span>
        <span className="tabular text-slate-100">
          {formatPercent(risk.probability)} <span className="text-muted-foreground">({formatPercent(risk.lower)} - {formatPercent(risk.upper)})</span>
        </span>
      </div>
      <div className="relative h-3 rounded-full bg-white/5">
        <div className={cn("absolute inset-y-0 rounded-full opacity-30", tone === "before" ? "bg-risk" : "bg-good")} style={{ left: scale(risk.lower), width: `calc(${scale(risk.upper)} - ${scale(risk.lower)})` }} />
        <div className={cn("absolute inset-y-0.5 w-1 rounded-full", tone === "before" ? "bg-risk" : "bg-good")} style={{ left: scale(risk.probability) }} />
        <div className="absolute inset-y-[-3px] w-px bg-slate-200/60" style={{ left: scale(target) }} title={`Target ${formatPercent(target, 0)}`} />
      </div>
    </div>
  );
}

function actionText(recommendation: Recommendation): string {
  if (recommendation.action_type === "none") return "No change";
  const parts = recommendation.changes.map(
    (change) => `${humanize(change.lever)} ${formatNumber(change.from_value)} -> ${formatNumber(change.to_value)} (${formatSigned(change.change_pct, 0)}%)`,
  );
  if (recommendation.tool_change) parts.push("Change the tool");
  return parts.join(" + ");
}

/** The recommended action, its parameter adjustments and the risk drop, revealed in sequence. */
function ActionHero({ recommendation }: { recommendation: Recommendation }) {
  const reduceMotion = useReducedMotion();
  const drop = recommendation.risk_before.probability - recommendation.risk_after.probability;
  const reveal = (delay: number) =>
    reduceMotion
      ? {}
      : { initial: { opacity: 0, y: 8 }, animate: { opacity: 1, y: 0 }, transition: { duration: 0.45, delay, ease: [0.2, 0.8, 0.2, 1] as const } };
  return (
    <div className="relative overflow-hidden rounded-xl border border-causal/35 bg-gradient-to-br from-causal/[0.09] via-transparent to-whatif/[0.07] p-4 shadow-[0_0_40px_-18px_var(--causal)]">
      <span className="pointer-events-none absolute -top-16 -right-10 size-40 rounded-full bg-causal/15 blur-3xl" aria-hidden />
      <motion.p className="hud-label !text-cyan-300/90" {...reveal(0)}>
        Recommended intervention
      </motion.p>
      <motion.p className="text-gradient mt-1 font-heading text-xl font-semibold leading-snug" {...reveal(0.08)}>
        {actionText(recommendation)}
      </motion.p>
      {recommendation.changes.length > 0 && (
        <ul className="mt-3 space-y-1.5">
          {recommendation.changes.map((change, index) => (
            <motion.li
              key={change.lever}
              className="flex flex-wrap items-center gap-2 rounded-lg border border-line bg-[#060a13]/70 px-3 py-2 text-xs"
              {...reveal(0.16 + index * 0.08)}
            >
              <span className="min-w-28 text-slate-300">{humanize(change.lever)}</span>
              <span className="tabular text-slate-400">{formatNumber(change.from_value)}</span>
              <ArrowRight className="size-3.5 text-causal" aria-hidden />
              <span className="tabular text-cyan-100">{formatNumber(change.to_value)}</span>
              <span className="tabular ml-auto rounded-full border border-causal/30 bg-causal/10 px-2 py-0.5 text-cyan-200">
                {formatSigned(change.change_pct, 0)}%
              </span>
            </motion.li>
          ))}
        </ul>
      )}
      <motion.div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs" {...reveal(0.3)}>
        <span className="flex items-center gap-1.5">
          <span className="hud-label">Risk</span>
          <span className="tabular text-rose-200">{formatPercent(recommendation.risk_before.probability)}</span>
          <ArrowRight className="size-3 text-muted-foreground" aria-hidden />
          <span className="tabular text-emerald-200">{formatPercent(recommendation.risk_after.probability)}</span>
        </span>
        {drop > 0 && <span className="tabular text-good">-{formatPercent(drop, 1).replace("%", "")} percentage points predicted</span>}
      </motion.div>
      {recommendation.causal_paths.length > 0 && (
        <motion.p className="mt-2 text-xs text-muted-foreground" {...reveal(0.38)}>
          <span className="hud-label mr-1.5">Root cause addressed</span>
          <span className="font-mono text-cyan-200">{recommendation.causal_paths[0]}</span>
        </motion.p>
      )}
      <motion.p className="mt-3 text-xs leading-relaxed text-slate-300" {...reveal(0.45)}>
        {recommendation.explanation}
      </motion.p>
    </div>
  );
}

/** The minimum effective single-lever change and the lever that helps least, as the brief asks for. */
function SmallestChanges({ recommendation }: { recommendation: Recommendation }) {
  const minimum = recommendation.minimum_effective_change;
  const least = recommendation.least_effective_lever;
  if (recommendation.action_type === "none" || (!minimum && !least)) return null;
  const rule =
    recommendation.selection_rule === "confidence"
      ? "enough simulated futures at or below the target"
      : "mean predicted risk at or below the target with the planning margin";
  return (
    <dl className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
      <div className="rounded-lg border border-line p-2">
        <dt className="text-muted-foreground">Minimum effective change (one lever)</dt>
        {minimum ? (
          <>
            <dd className="text-sm text-slate-100">
              {minimum.change.change_pct > 0 ? "Increase" : "Reduce"} {humanize(minimum.change.lever)} by {formatNumber(Math.abs(minimum.change.change_pct), 0)}%
            </dd>
            <dd className="text-[10px] text-muted-foreground">
              predicted risk {formatPercent(minimum.risk.probability)} ({formatPercent(minimum.risk.lower)}-{formatPercent(minimum.risk.upper)}), cost {formatNumber(minimum.cost, 1)}
              {minimum.meets_target ? "" : "; fell short when re-checked with fresh noise"}
            </dd>
          </>
        ) : (
          <dd className="text-slate-300">No single lever reaches the target ({rule}).</dd>
        )}
      </div>
      {least && (
        <div className="rounded-lg border border-line p-2">
          <dt className="text-muted-foreground">Lever with the least effect</dt>
          <dd className="text-sm text-slate-100">{humanize(least.variable)}</dd>
          <dd className="text-[10px] text-muted-foreground">best single change: {formatSigned(-least.best_risk_reduction * 100, 1)} points of risk</dd>
        </div>
      )}
    </dl>
  );
}

function RecommendationCard({ recommendation, provenanceNode, onApply, applying }: {
  recommendation: Recommendation;
  provenanceNode: React.ReactNode;
  onApply: () => void;
  applying: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const confidence = recommendation.confidence;
  const source = useDataSource();
  return (
    <Panel index={0} demo="recommendation" testId="recommendation-card" title="CausalTwin recommendation" subtitle="Cheapest evaluated change that brings predicted risk below the target" icon={<Lightbulb className="size-4" />} actions={<>{provenanceNode}<TimingChip ms={recommendation.search_ms} label="search" /></>}>
      <div className="space-y-4 text-sm">
        {recommendation.headline && (
          <p data-testid="recommendation-headline" className="rounded-lg border border-causal/30 bg-causal/[0.06] p-3 text-sm leading-relaxed text-cyan-50">
            {recommendation.headline}
          </p>
        )}
        {recommendation.act_by && (
          <p data-testid="act-by" className="flex items-start gap-2 rounded-lg border border-warn/30 bg-warn/[0.06] p-2.5 text-xs leading-relaxed text-amber-100">
            <Timer aria-hidden className="mt-0.5 size-3.5 shrink-0" />
            <span>
              {recommendation.act_by.sentence}{" "}
              <span className="text-muted-foreground">
                (the same action re-simulated with a delay of{" "}
                {recommendation.act_by.delays_steps.slice(0, 4).map((delay) => `${delay}`).join(", ")}... steps)
              </span>
            </span>
          </p>
        )}
        <ActionHero key={actionText(recommendation)} recommendation={recommendation} />
        <div className="space-y-3">
          <RiskBar label="Predicted risk before" risk={recommendation.risk_before} target={recommendation.target_risk} tone="before" />
          <RiskBar label="Predicted risk after" risk={recommendation.risk_after} target={recommendation.target_risk} tone="after" />
        </div>
        <dl className="grid grid-cols-3 gap-2 text-xs">
          <div className="rounded-lg border border-line p-2">
            <dt className="text-muted-foreground">Cost</dt>
            <dd className="tabular text-base text-slate-100">{formatNumber(recommendation.cost, 1)}</dd>
            <dd className="text-[10px] text-muted-foreground">illustrative units</dd>
          </div>
          <div className="rounded-lg border border-line p-2">
            <dt className="text-muted-foreground">Time to effect</dt>
            <dd className="tabular text-base text-slate-100">{recommendation.time_to_effect_seconds === null ? "-" : `${recommendation.time_to_effect_seconds} s`}</dd>
            <dd className="text-[10px] text-muted-foreground">from the causal lags</dd>
          </div>
          <div className="rounded-lg border border-line p-2">
            <dt className="text-muted-foreground">Meets target</dt>
            <dd className={cn("text-base", recommendation.meets_target ? "text-good" : "text-warn")}>{recommendation.meets_target ? "Yes" : "No"}</dd>
            <dd className="text-[10px] text-muted-foreground">target {formatPercent(recommendation.target_risk, 0)}</dd>
          </div>
        </dl>
        {recommendation.side_effects.length > 0 && (
          <p className="text-xs text-amber-200">Side effects: {recommendation.side_effects.join("; ")}</p>
        )}
        <SmallestChanges recommendation={recommendation} />
        <div>
          <button type="button" className="flex w-full items-center justify-between gap-2" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded}>
            <ConfidenceBar className="flex-1" label="Confidence" value={confidence.combined} />
            <ChevronDown className={cn("size-4 text-muted-foreground transition-transform", expanded && "rotate-180")} aria-hidden />
          </button>
          {expanded && (
            <div className="mt-2 space-y-1.5 rounded-lg border border-line p-3">
              <ConfidenceBar label="Path edges" value={confidence.path_edge_confidence} explanation="Lowest bootstrap confidence among the edges on the causal path." />
              <ConfidenceBar label="Interval" value={confidence.interval_score} explanation="1 means a tight predicted risk interval; 0 means the interval is as wide as the risk itself." />
              <ConfidenceBar label="Validation" value={confidence.validation_score} explanation="Held-out accuracy (R squared, or AUC rescaled) of the equations on the path." />
              <p className="pt-1 text-[11px] leading-relaxed text-muted-foreground">{confidence.explanation}</p>
            </div>
          )}
        </div>
        {recommendation.causal_paths.length > 1 && (
          <p className="text-xs text-muted-foreground">
            All causal paths: <span className="font-mono text-cyan-200">{recommendation.causal_paths.join("; ")}</span>
          </p>
        )}
        {source.has_simulator ? (
          <Button
            onClick={onApply}
            disabled={applying || recommendation.action_type === "none"}
            className="w-full bg-gradient-to-r from-cyan-400 to-sky-400 font-semibold text-slate-950 shadow-[0_0_28px_-8px_var(--causal)] hover:shadow-[0_0_36px_-6px_var(--causal)]"
          >
            <Sparkles aria-hidden /> {applying ? "Applying..." : "Apply to the live machine"}
          </Button>
        ) : (
          <p className="rounded-lg border border-causal/30 bg-causal/5 p-2 text-xs leading-relaxed text-cyan-100">
            Advisory: the live data comes from {source.description}. Make this change on the machine and watch the
            risk here.
          </p>
        )}
      </div>
    </Panel>
  );
}

/** What each predictive baseline does, for the selector's help text. */
const BASELINE_EXPLANATIONS: Record<BaselineMethod, string> = {
  counterfactual:
    "Predict-then-optimize: the same candidate actions CausalTwin searches (same grid, costs, target and planning margin), each scored by the XGBoost failure predictor. It can only change a lever's value in the model's input row; the temperatures and other readings stay as they are now, so it cannot see effects that flow through them.",
  actionable_shap:
    "Actionable SHAP: the feature with the largest positive SHAP value among the four levers and tool wear. A lever is moved in the direction the ML model says lowers risk; tool wear becomes a tool change.",
  naive_shap:
    "Naive SHAP: the feature with the largest positive SHAP value, mapped to an engineer's action: a lever is moved in the direction the ML model says lowers risk; vibration becomes \"damp vibration\" (remove its noise), a hot bearing or coolant becomes more coolant, motor current becomes less load, tool wear becomes a tool change, ambient temperature means no action. The mapping is a modelling choice, documented in the backend.",
};

const BASELINE_FALLBACK_LABELS: Record<BaselineMethod, string> = {
  counterfactual: "B3: predict-then-optimize",
  actionable_shap: "B2: actionable SHAP",
  naive_shap: "B1: naive SHAP",
};

function BaselineCard({ actions, labels, main }: {
  actions: Partial<Record<BaselineMethod, BaselineAction>>;
  labels: Partial<Record<BaselineMethod, string>>;
  main: BaselineMethod;
}) {
  const [selected, setSelected] = useState<BaselineMethod>(main);
  const methods = (["counterfactual", "actionable_shap", "naive_shap"] as const).filter((method) => actions[method]);
  const action = actions[selected] ?? actions[main] ?? null;
  const labelOf = (method: BaselineMethod) => labels[method] ?? BASELINE_FALLBACK_LABELS[method];
  // The six largest contributions by size, always including the blamed feature, then sorted by signed
  // value: features that push risk up at the top, those that push it down at the bottom.
  const data = useMemo(() => {
    const entries = Object.entries(action?.shap_values ?? {});
    const largest = [...entries].sort((first, second) => Math.abs(second[1]) - Math.abs(first[1])).slice(0, 6);
    const blamed = entries.find(([name]) => name === action?.blamed_feature);
    if (blamed && !largest.some(([name]) => name === blamed[0])) largest[largest.length - 1] = blamed;
    return largest
      .sort((first, second) => second[1] - first[1])
      .map(([name, value]) => ({ name: humanize(name), value, blamed: name === action?.blamed_feature }));
  }, [action]);
  const searches = action?.method === "counterfactual";
  return (
    <Panel index={1} title="Predictive baselines for the same moment" subtitle={action ? labelOf(action.method) : "XGBoost failure predictor"} icon={<TriangleAlert className="size-4 text-warn" />}
      actions={<InfoTip>{action ? BASELINE_EXPLANATIONS[action.method] : BASELINE_EXPLANATIONS[main]}</InfoTip>}>
      {methods.length > 1 && (
        <ToggleGroup type="single" value={action?.method ?? main} onValueChange={(value) => value && setSelected(value as BaselineMethod)} variant="outline" size="sm" aria-label="Baseline method" className="mb-3">
          {methods.map((method) => (
            <ToggleGroupItem key={method} value={method} aria-label={labelOf(method)}>
              {labelOf(method).split(":")[0]}
              {method === main && <span className="ml-1 text-[9px] text-amber-200">main</span>}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      )}
      {!action ? (
        <EmptyState title="No baseline action" />
      ) : (
        <div className="space-y-3 text-sm">
          <div className="rounded-lg border border-warn/30 bg-warn/5 p-3">
            <p className="text-xs text-muted-foreground">{searches || action.kind === "none" ? "Would do" : "Blames"}</p>
            <p className="font-heading text-lg text-amber-100">
              {action.kind === "none"
                ? "Nothing"
                : searches
                  ? action.kind === "tool_change"
                    ? "Tool change"
                    : action.changes.map((change) => `${humanize(change.lever)} ${formatSigned(change.change_pct, 0)}%`).join(", ")
                  : humanize(action.blamed_feature)}
            </p>
            <p className="mt-1 text-xs text-slate-300">{action.description}</p>
          </div>
          <p className="text-xs text-muted-foreground">
            Baseline&apos;s own predicted failure probability (next 30 steps): <span className="tabular text-slate-200">{formatPercent(action.predicted_risk)}</span>
            {action.predicted_risk_after !== null && action.kind !== "none" && (
              <>
                {" "}to <span className="tabular text-slate-200">{formatPercent(action.predicted_risk_after)}</span> after its action
              </>
            )}{" "}
            - cost <span className="tabular text-slate-200">{formatNumber(action.cost, 1)}</span>
          </p>
          {searches && action.kind !== "none" && (
            <p className="text-[11px] leading-relaxed text-muted-foreground">
              This prediction holds bearing and coolant temperature, vibration and motor current at their current readings while a lever moves, so it is not
              what the machine would do. The Benchmark page shows how often that difference matters.
            </p>
          )}
          <p className="text-[11px] text-muted-foreground">SHAP values of the same model at this moment (what B1 and B2 rank):</p>
          <div className="h-48" data-testid="shap-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data} layout="vertical" margin={{ top: 0, right: 8, bottom: 14, left: 20 }}>
                <XAxis
                  type="number"
                  tick={{ fontSize: 9, fill: "#64748b" }}
                  label={{ value: "pushes risk up / down (log-odds)", position: "insideBottom", offset: -10, fontSize: 10, fill: "#94a3b8" }}
                />
                <YAxis type="category" dataKey="name" tick={{ fontSize: 10, fill: "#cbd5e1" }} width={90} />
                <Tooltip
                  contentStyle={{ background: "#0b1120", border: "1px solid rgb(148 163 184 / 0.2)", fontSize: 11 }}
                  formatter={(value) => [`${formatNumber(Number(value), 3)} (${Number(value) >= 0 ? "pushes risk up" : "pushes risk down"})`, "SHAP (log-odds)"]}
                />
                <ReferenceLine x={0} stroke="#475569" />
                <Bar dataKey="value" isAnimationActive={false}>
                  {data.map((entry) => (
                    <Cell key={entry.name} fill={entry.value >= 0 ? "#fb7185" : "#34d399"} stroke={entry.blamed ? "#fde68a" : undefined} strokeWidth={entry.blamed ? 1.5 : 0} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-[10px] text-muted-foreground">
            <span className="text-rose-300">Red</span>: pushes predicted risk up. <span className="text-emerald-300">Green</span>: pushes it down.
            {action.blamed_feature !== "none" && !searches ? " The outlined bar is the blamed feature." : ""}
          </p>
        </div>
      )}
    </Panel>
  );
}

function PathChain({ path }: { path: RootCausePath }) {
  return (
    <div className="rounded-lg border border-line p-3">
      <div className="flex flex-wrap items-center gap-1.5">
        {path.nodes.map((node, index) => (
          <span key={`${node.variable}-${index}`} className="flex items-center gap-1.5">
            <span className="rounded-md border border-risk/30 bg-risk/10 px-2 py-1 text-xs text-rose-100">
              {humanize(node.variable)} <span className="tabular text-rose-300">{formatSigned(node.change, 2)} {node.unit}</span>
            </span>
            <ArrowRight className="size-3.5 text-risk" aria-hidden />
          </span>
        ))}
        <span className="rounded-md border border-risk/50 bg-risk/20 px-2 py-1 text-xs font-medium text-rose-100">failure risk</span>
      </div>
      <div className="mt-2 flex items-center gap-2">
        <div className="h-1.5 flex-1 rounded-full bg-white/5">
          <div className="h-full rounded-full bg-risk" style={{ width: `${Math.max(2, path.share * 100)}%` }} />
        </div>
        <span className="tabular w-12 text-right text-xs text-slate-300">{formatPercent(path.share, 0)}</span>
      </div>
      <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground">{path.explanation}</p>
    </div>
  );
}

type SortKey = "rank" | "risk" | "cost" | "risk_reduction";

function CandidateTable({ candidates }: { candidates: CandidateResult[] }) {
  const [sortKey, setSortKey] = useState<SortKey>("rank");
  const [ascending, setAscending] = useState(true);
  const sorted = useMemo(() => {
    const list = [...candidates];
    list.sort((first, second) => (ascending ? 1 : -1) * (first[sortKey] - second[sortKey]));
    return list;
  }, [candidates, sortKey, ascending]);
  const container = useRef<HTMLDivElement>(null);
  // eslint-disable-next-line react-hooks/incompatible-library -- the virtualizer is used as documented by TanStack
  const virtualizer = useVirtualizer({ count: sorted.length, getScrollElement: () => container.current, estimateSize: () => 34, overscan: 12 });
  const header = (key: SortKey, label: string) => (
    <button
      type="button"
      className="flex items-center gap-1 hover:text-slate-100"
      onClick={() => {
        if (key === sortKey) setAscending((value) => !value);
        else {
          setSortKey(key);
          setAscending(key === "rank" || key === "risk" || key === "cost");
        }
      }}
      aria-label={`Sort by ${label}`}
    >
      {label} <ArrowUpDown className="size-3" aria-hidden />
    </button>
  );
  const columns = "grid grid-cols-[56px_1fr_120px_130px_90px_70px] items-center gap-2 px-3";
  return (
    <Panel index={5} expert title={`Every evaluated option (${candidates.length})`} subtitle="The optimizer's full search, ranked: options that reach the target first, cheapest first" className="col-span-full">
      <div role="table" aria-label="Evaluated candidate interventions" aria-rowcount={sorted.length + 1}>
        <div role="rowgroup">
          <div className={cn(columns, "border-b border-line pb-2 text-[11px] uppercase tracking-wider text-muted-foreground")} role="row" aria-rowindex={1}>
            <span role="columnheader">{header("rank", "Rank")}</span>
            <span role="columnheader">Option</span>
            <span role="columnheader">{header("risk", "Predicted risk")}</span>
            <span role="columnheader">90% interval</span>
            <span role="columnheader">{header("risk_reduction", "Reduction")}</span>
            <span role="columnheader">{header("cost", "Cost")}</span>
          </div>
        </div>
        {/* The scrolling body is focusable so keyboard users can scroll it. */}
        <div ref={container} className="h-80 overflow-y-auto" role="rowgroup" tabIndex={0} aria-label="Evaluated options, scrollable">
          <div role="presentation" style={{ height: virtualizer.getTotalSize(), position: "relative" }}>
            {virtualizer.getVirtualItems().map((item) => {
              const candidate = sorted[item.index];
              return (
                <div
                  key={candidate.label}
                  role="row"
                  aria-rowindex={item.index + 2}
                  className={cn(columns, "absolute inset-x-0 border-b border-line/50 text-xs", candidate.meets_target && "text-emerald-100")}
                  style={{ height: item.size, transform: `translateY(${item.start}px)` }}
                >
                  <span role="cell" className="tabular text-muted-foreground">{candidate.rank}</span>
                  <span role="cell" className="truncate">{candidate.label}</span>
                  <span role="cell" className="tabular">{formatPercent(candidate.risk)}</span>
                  <span role="cell" className="tabular text-muted-foreground">
                    {formatPercent(candidate.risk_lower)} - {formatPercent(candidate.risk_upper)}
                  </span>
                  <span role="cell" className="tabular">{formatPoints(candidate.risk_reduction)}</span>
                  <span role="cell" className="tabular">{formatNumber(candidate.cost, 1)}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </Panel>
  );
}

function VerificationPanel({ recommendation, horizon, truthEvery }: {
  recommendation: Recommendation | undefined;
  horizon: number | null;
  truthEvery: number | null;
}) {
  const events = useLiveStore((state) => state.events);
  const riskPoints = useLiveStore((state) => state.riskPoints);
  const applied = useMemo(() => [...events].reverse().find((event) => event.event_type === "recommendation_applied"), [events]);
  const since = useMemo(() => (applied ? riskPoints.filter((point) => point.step >= applied.step) : []), [applied, riskPoints]);
  const latest = since[since.length - 1];
  // Ground truth is computed only every few steps, so show its most recent actual value.
  const latestTruth = useMemo(() => [...since].reverse().find((point) => point.truth !== null), [since]);
  return (
    <Panel index={4} demo="verification" title="Verification: predicted versus observed" subtitle="After applying, watch the risk on the live machine" icon={<ShieldCheck className="size-4" />}>
      {!applied ? (
        <EmptyState title="Nothing applied yet" hint="Apply a recommendation, then watch the observed risk here. The live simulation must be running." />
      ) : (
        <div className="space-y-3 text-sm">
          <dl className="grid grid-cols-3 gap-2 text-xs">
            <div className="rounded-lg border border-line p-2">
              <dt className="text-muted-foreground">Predicted after</dt>
              <dd className="tabular text-base text-slate-100">{formatPercent(recommendation?.risk_after.probability)}</dd>
            </div>
            <div className="rounded-lg border border-line p-2">
              <dt className="text-muted-foreground">Twin estimate now</dt>
              <dd className="tabular text-base text-cyan-100">{formatPercent(latest?.twin)}</dd>
            </div>
            <div className="rounded-lg border border-good/30 bg-good/5 p-2">
              <dt className="text-emerald-300">Ground truth now</dt>
              <dd className="tabular text-base text-emerald-100">{formatPercent(latestTruth?.truth)}</dd>
              {latestTruth && <dd className="tabular text-[10px] text-muted-foreground">at step {latestTruth.step}</dd>}
            </div>
          </dl>
          <p className="text-xs text-muted-foreground">
            Applied at step <span className="tabular text-slate-200">{applied.step}</span>;{" "}
            {latest ? `${latest.step - applied.step} steps observed${horizon ? ` (prediction horizon ${horizon} steps)` : ""}.` : "waiting for live updates."}
          </p>
          <div className="h-40">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={since} margin={{ top: 4, right: 8, bottom: 0, left: -12 }}>
                <XAxis dataKey="step" tick={{ fontSize: 9, fill: "#64748b" }} />
                <YAxis tick={{ fontSize: 9, fill: "#64748b" }} tickFormatter={(value) => formatPercent(Number(value), 0)} />
                <Tooltip contentStyle={{ background: "#0b1120", border: "1px solid rgb(148 163 184 / 0.2)", fontSize: 11 }} formatter={(value, name) => [formatPercent(Number(value)), name === "truth" ? "Simulator ground truth" : "Twin estimate"]} />
                {recommendation && <ReferenceLine y={recommendation.risk_after.probability} stroke="#a78bfa" strokeDasharray="4 3" label={{ value: "predicted", fill: "#a78bfa", fontSize: 9, position: "insideTopRight" }} />}
                <Line dataKey="twin" stroke="#22d3ee" dot={false} isAnimationActive={false} />
                <Line dataKey="truth" stroke="#34d399" strokeDasharray="4 3" dot={{ r: 2.5, fill: "#34d399", strokeWidth: 0 }} isAnimationActive={false} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <GroundTruthBadge />
            <span className="text-[11px] text-muted-foreground">
              Dots are computed ground-truth values{truthEvery ? ` (every ${truthEvery} steps while running live)` : ""}; the dashed line between them is
              interpolation.
            </span>
          </div>
        </div>
      )}
    </Panel>
  );
}

export function Advisor() {
  // A restart of the simulation (reset or demo start) recomputes the advice for the new run.
  const runId = useLiveStore((state) => state.runId);
  const recommendation = useApi(() => api.recommend(), `recommend-${runId}`);
  const rootCause = useApi(() => api.rootCause(), `root-cause-${runId}`);
  const dose = useApi(() => api.doseResponse(), `dose-${runId}`);
  const config = useApi(() => api.config(), "config");
  const horizon = Number(config.data?.engine.whatif_horizon ?? 0) || null;
  const targetRisk = recommendation.data?.recommendation.target_risk ?? config.data?.optimizer.target_risk;
  const setStatus = useLiveStore((state) => state.setStatus);
  const [applying, setApplying] = useState(false);
  const [applyMessage, setApplyMessage] = useState<string | null>(null);

  const apply = async () => {
    setApplying(true);
    setApplyMessage(null);
    try {
      const response = await api.apply();
      setStatus(response.status);
      setApplyMessage(response.status.running ? "Applied. Watch the verification panel." : "Applied. The simulation is paused: resume it to see the effect.");
    } catch (caught) {
      setApplyMessage(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setApplying(false);
    }
  };

  const data = recommendation.data;
  return (
    <div>
      <PageHeader eyebrow="Module 04 / Recommendation engine" title="Intervention Advisor" description="The cheapest change that keeps the machine below the target risk, why it works, and how sure the twin is.">
        <DataSourceBadge />
        <Button size="sm" variant="outline" onClick={() => { recommendation.reload(); rootCause.reload(); dose.reload(); }}>
          <RefreshCw aria-hidden /> Recompute for the current state
        </Button>
      </PageHeader>
      <Takeaway>
        CausalTwin tries hundreds of possible changes on its model of the machine and recommends the cheapest one that brings the
        failure risk under the target. The standard machine-learning advice for the same moment is shown next to it.
      </Takeaway>
      {applyMessage && (
        <p className="mb-3 flex items-center gap-2 text-sm text-emerald-200" role="status">
          <CircleCheck className="size-4" aria-hidden /> {applyMessage}
        </p>
      )}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {recommendation.error ? (
          <Panel title="CausalTwin recommendation" demo="recommendation">
            <ErrorState message={recommendation.error} onRetry={recommendation.reload} />
          </Panel>
        ) : !data ? (
          <Panel title="CausalTwin recommendation" demo="recommendation">
            <PanelSkeleton rows={8} />
          </Panel>
        ) : (
          <RecommendationCard
            recommendation={data.recommendation}
            provenanceNode={<HowComputed provenance={data.provenance} title="How the recommendation was searched" />}
            onApply={() => void apply()}
            applying={applying}
          />
        )}
        {data ? (
          <BaselineCard
            actions={Object.keys(data.baseline_actions ?? {}).length ? data.baseline_actions : data.baseline_action ? { [data.baseline_action.method ?? "naive_shap"]: data.baseline_action } : {}}
            labels={data.baseline_labels ?? {}}
            main={data.main_baseline ?? data.baseline_action?.method ?? "counterfactual"}
          />
        ) : (
          <Panel title="Predictive baselines"><LoadingOrError state={recommendation} rows={6} /></Panel>
        )}
        <Panel index={2} title="Root cause" subtitle="Ranked causal paths that explain the current risk" actions={<HowComputed provenance={rootCause.data?.provenance} />}>
          {rootCause.error ? (
            <ErrorState message={rootCause.error} onRetry={rootCause.reload} />
          ) : !rootCause.data ? (
            <PanelSkeleton rows={5} />
          ) : (
            <BelowTargetFold risk={rootCause.data.result.risk?.probability} target={targetRisk}>
              {rootCause.data.result.paths.length === 0 ? (
                <EmptyState title="No risk-increasing causal path right now" />
              ) : (
                <div className="space-y-2">
                  {rootCause.data.result.paths.map((path) => (
                    <PathChain key={path.description} path={path} />
                  ))}
                </div>
              )}
            </BelowTargetFold>
          )}
        </Panel>
        <Panel index={3} title="Symptoms, not causes, and ineffective levers" subtitle="Acting on these does not change the risk">
          <div className="space-y-3 text-xs">
            {(rootCause.data?.result.symptoms ?? []).map((symptom) => (
              <div key={symptom.variable} className="rounded-lg border border-warn/30 bg-warn/5 p-2.5">
                <p className="font-medium text-amber-100">
                  {humanize(symptom.variable)} <span className="rounded bg-warn/20 px-1 text-[9px] uppercase">symptom</span>
                </p>
                <p className="mt-0.5 leading-relaxed text-slate-300">{symptom.explanation}</p>
              </div>
            ))}
            {data && isBelowTarget(data.recommendation.risk_before.probability, data.recommendation.target_risk) ? (
              <p data-testid="ineffective-hidden" className="rounded-lg border border-line p-2.5 leading-relaxed text-muted-foreground">
                Ineffective levers are assessed only when the predicted risk is above the {formatPercent(data.recommendation.target_risk, 0)} target. It is{" "}
                {formatPercent(data.recommendation.risk_before.probability)} now, so no change can lower it by much and every lever would look
                &quot;ineffective&quot; for that reason alone.
              </p>
            ) : (
              (data?.recommendation.ineffective ?? []).map((item) => (
                <div key={item.variable} className="rounded-lg border border-line p-2.5">
                  <p className="font-medium text-slate-200">{humanize(item.variable)}</p>
                  <p className="mt-0.5 leading-relaxed text-muted-foreground">{item.reason}</p>
                </div>
              ))
            )}
          </div>
        </Panel>
        <VerificationPanel recommendation={data?.recommendation} horizon={horizon} truthEvery={config.data?.live.truth_every_steps ?? null} />
        <Panel
          index={5}
          title="Dose-response for each lever"
          subtitle="Predicted risk if only one lever changes, from -30% to +30%"
          className="col-span-full"
          actions={<HowComputed provenance={dose.data?.provenance} title="How the dose-response curves were computed" />}
        >
          {dose.error ? (
            <ErrorState message={dose.error} onRetry={dose.reload} />
          ) : !dose.data ? (
            <PanelSkeleton rows={4} />
          ) : (
            <DoseResponseCurves data={dose.data.dose_response} />
          )}
        </Panel>
        {data && <CandidateTable candidates={data.recommendation.candidates} />}
      </div>
    </div>
  );
}
