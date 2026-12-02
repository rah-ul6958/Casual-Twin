"use client";

/**
 * Dose-response curves: predicted failure risk against the percent change of each lever, at the current
 * state, one small chart per lever. The dashed red line is the target; the green line marks each lever's
 * smallest change that reaches it (the overall minimum effective change is labelled).
 */

import { Area, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { formatNumber, formatPercent, formatSigned, humanize } from "@/lib/format";
import type { DoseCurve, DoseResponse } from "@/lib/types";

/** The lever and change with the smallest qualifying change (lower risk first among equal sizes). */
function overallMinimum(curves: DoseCurve[]): { lever: string; pct: number } | null {
  let best: { lever: string; pct: number; risk: number } | null = null;
  for (const curve of curves) {
    if (curve.minimum_effective_pct === null) continue;
    const point = curve.points.find((item) => item.change_pct === curve.minimum_effective_pct);
    const candidate = { lever: curve.lever, pct: curve.minimum_effective_pct, risk: point?.risk ?? 1 };
    if (
      !best ||
      Math.abs(candidate.pct) < Math.abs(best.pct) - 1e-9 ||
      (Math.abs(Math.abs(candidate.pct) - Math.abs(best.pct)) < 1e-9 && candidate.risk < best.risk)
    ) {
      best = candidate;
    }
  }
  return best ? { lever: best.lever, pct: best.pct } : null;
}

export function DoseResponseCurves({ data }: { data: DoseResponse }) {
  const minimum = overallMinimum(data.curves);
  const highest = Math.max(data.target_risk * 1.5, ...data.curves.flatMap((curve) => curve.points.map((point) => point.upper)));
  return (
    <div className="space-y-2" data-testid="dose-response">
      {data.no_change_needed && (
        <p className="rounded-lg border border-good/25 bg-good/5 p-2.5 text-xs text-emerald-100" data-testid="dose-no-change-needed">
          Risk is already below the target ({formatPercent(data.baseline_risk, 1)} against {formatPercent(data.target_risk, 0)}): no change is
          needed. The curves still show how each lever would move it.
        </p>
      )}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {data.curves.map((curve) => {
          const rows = [
            ...curve.points.map((point) => ({ pct: point.change_pct, risk: point.risk, band: [point.lower, point.upper] })),
            { pct: 0, risk: data.baseline_risk, band: [data.baseline_risk, data.baseline_risk] },
          ].sort((first, second) => first.pct - second.pct);
          const isOverall = minimum?.lever === curve.lever;
          return (
            <div key={curve.lever} className="rounded-lg border border-line p-2">
              <p className="flex flex-wrap items-baseline justify-between gap-1 text-xs">
                <span className="text-slate-100">{humanize(curve.lever)}</span>
                <span className="text-[10px] text-muted-foreground">
                  {data.no_change_needed
                    ? "no change needed"
                    : curve.minimum_effective_pct === null
                      ? "no change on this lever alone reaches the target"
                      : `${isOverall ? "minimum effective change" : "smallest change that works"}: ${formatSigned(curve.minimum_effective_pct, 0)}%`}
                </span>
              </p>
              <div className="h-32">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={rows} margin={{ top: 6, right: 6, bottom: 0, left: -18 }}>
                    <XAxis
                      dataKey="pct"
                      type="number"
                      domain={[-30, 30]}
                      ticks={[-30, -15, 0, 15, 30]}
                      tick={{ fontSize: 9, fill: "#64748b" }}
                      tickFormatter={(value) => (Math.round(Number(value)) === 0 ? "now" : `${formatSigned(Math.round(Number(value)), 0)}%`)}
                    />
                    <YAxis domain={[0, highest]} tick={{ fontSize: 9, fill: "#64748b" }} tickFormatter={(value) => formatPercent(Number(value), 0)} />
                    <Tooltip
                      contentStyle={{ background: "#0b1120", border: "1px solid rgb(148 163 184 / 0.2)", fontSize: 11 }}
                      labelFormatter={(value) => `${humanize(curve.lever)} ${formatSigned(Number(value), 0)}%`}
                      formatter={(value) => (Array.isArray(value) ? value.map((item) => formatPercent(Number(item), 1)).join(" to ") : formatPercent(Number(value), 1))}
                    />
                    <Area dataKey="band" stroke="none" fill="#a78bfa" fillOpacity={0.15} isAnimationActive={false} name="90% interval" />
                    <Line dataKey="risk" stroke="#a78bfa" dot={false} strokeWidth={1.6} isAnimationActive={false} name="predicted risk" />
                    <ReferenceLine y={data.target_risk} stroke="#f43f5e" strokeDasharray="4 3" label={{ value: "target", position: "insideTopRight", fontSize: 9, fill: "#fda4af" }} />
                    <ReferenceLine x={0} stroke="#475569" />
                    {curve.minimum_effective_pct !== null && (
                      <ReferenceLine x={curve.minimum_effective_pct} stroke="#34d399" strokeDasharray={isOverall ? undefined : "3 3"} strokeWidth={isOverall ? 2 : 1} />
                    )}
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </div>
          );
        })}
      </div>
      <p className="text-[11px] leading-relaxed text-muted-foreground">
        Predicted failure risk within the horizon when only that lever changes, everything else as now (no change: {formatPercent(data.baseline_risk, 1)}).
        Dashed red line: the {formatPercent(data.target_risk, 0)} target. Green line: the smallest change on that lever that reaches it under the
        optimizer&apos;s rule ({data.selection_rule}); the solid one is the minimum effective change overall
        {minimum ? ` (${humanize(minimum.lever)} ${formatSigned(minimum.pct, 0)}%)` : ""}. Computed in {formatNumber(data.computation_ms, 0)} ms.
      </p>
    </div>
  );
}
