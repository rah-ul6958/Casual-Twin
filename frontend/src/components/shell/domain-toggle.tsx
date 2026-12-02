"use client";

/**
 * Domain selector (Phase 7, task C5): the same engine, optimizer and UI on the simulated CNC spindle or the
 * simulated cloud service. Switching starts a fresh run of this viewer's simulation on the server, then the
 * page reloads so every view fetches the new domain's graph, levers and results.
 */

import { useState } from "react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api } from "@/lib/api";
import { useDataSource } from "@/lib/data-source";
import { useLiveStore } from "@/lib/store";
import { useApi } from "@/lib/use-api";
import { cn } from "@/lib/utils";

export function DomainToggle() {
  const status = useLiveStore((state) => state.status);
  const source = useDataSource();
  const domains = useApi(() => api.domains(), `domains-${status?.domain ?? "unknown"}`);
  const [switching, setSwitching] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const listing = domains.data;
  if (!listing || !listing.can_switch || !source.has_simulator) return null;
  const current = status?.domain ?? listing.current;

  const choose = async (name: string) => {
    if (name === current || switching) return;
    setSwitching(name);
    setError(null);
    try {
      await api.setDomain(name);
      window.location.reload();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
      setSwitching(null);
    }
  };

  return (
    <div className="hidden items-center gap-1.5 md:flex">
      <div
        className="flex items-center rounded-full border border-line bg-white/[0.02] p-0.5 text-[11px]"
        role="group"
        aria-label="Simulated domain"
        data-testid="domain-toggle"
      >
        {listing.domains.map((domain) => (
          <Tooltip key={domain.name}>
            <TooltipTrigger asChild>
              <button
                type="button"
                aria-pressed={current === domain.name}
                disabled={switching !== null}
                onClick={() => void choose(domain.name)}
                className={cn(
                  "rounded-full px-2.5 py-0.5 transition-colors disabled:opacity-60",
                  current === domain.name ? "bg-whatif/15 text-violet-100" : "text-slate-400 hover:text-slate-200",
                )}
              >
                {switching === domain.name ? "Switching..." : domain.label}
              </button>
            </TooltipTrigger>
            <TooltipContent className="max-w-xs text-xs leading-relaxed">
              {domain.description} A failure here is: {domain.outcome_label}. Switching starts a fresh simulation for
              you only.
            </TooltipContent>
          </Tooltip>
        ))}
      </div>
      {error && (
        <span className="max-w-48 truncate text-[11px] text-rose-300" role="alert" title={error}>
          {error}
        </span>
      )}
    </div>
  );
}
