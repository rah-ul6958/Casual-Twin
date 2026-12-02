"use client";

/**
 * "Ask the Twin": a chat panel whose answers come only from the twin's own functions (task C3). Every
 * answer shows where it came from (a language model, or a fixed template) and, under "How I got this",
 * each tool call with its result. The backend withholds model answers containing numbers no tool returned.
 */

import { ChevronDown, MessageCircleQuestion, Send } from "lucide-react";
import { useState, type FormEvent } from "react";

import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { api } from "@/lib/api";
import type { AssistantAnswer } from "@/lib/types";
import { useApi } from "@/lib/use-api";
import { cn } from "@/lib/utils";

const SUGGESTIONS = [
  "Why is risk rising?",
  "What if I cut load by 10%?",
  "Is vibration a cause?",
  "What should I do?",
  "How did the benchmark go?",
];
// The same questions for the simulated cloud service (Phase 7, task C5).
const CLOUD_SUGGESTIONS = [
  "Why is risk rising?",
  "What if I add replicas by 20%?",
  "Is log volume a cause?",
  "What should I do?",
];

function ToolCalls({ answer }: { answer: AssistantAnswer }) {
  const [open, setOpen] = useState(false);
  if (answer.tool_calls.length === 0) return null;
  return (
    <div className="mt-2">
      <button type="button" className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-slate-200" onClick={() => setOpen((value) => !value)} aria-expanded={open}>
        <ChevronDown className={cn("size-3.5 transition-transform", open && "rotate-180")} aria-hidden />
        How I got this ({answer.tool_calls.length} tool call{answer.tool_calls.length === 1 ? "" : "s"})
      </button>
      {open && (
        <div className="mt-1.5 space-y-2">
          {answer.tool_calls.map((call, index) => (
            <div key={`${call.name}-${index}`} className="rounded-md border border-line bg-black/30 p-2">
              <p className="font-mono text-[11px] text-cyan-200">
                {call.name}({Object.entries(call.arguments).map(([key, value]) => `${key}=${JSON.stringify(value)}`).join(", ")})
              </p>
              <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-words font-mono text-[10px] leading-relaxed text-slate-400" tabIndex={0}>
                {JSON.stringify(call.output, null, 2)}
              </pre>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function AssistantPanel({ open, onClose }: { open: boolean; onClose: () => void }) {
  const status = useApi(() => api.assistantStatus(), "assistant-status");
  const config = useApi(() => api.config(), "config");
  const suggestions = config.data?.domain?.name === "cloud" ? CLOUD_SUGGESTIONS : SUGGESTIONS;
  const [question, setQuestion] = useState("");
  const [answers, setAnswers] = useState<AssistantAnswer[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const send = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || busy) return;
    setBusy(true);
    setError(null);
    try {
      const answer = await api.askTwin(trimmed);
      setAnswers((previous) => [...previous, answer]);
      setQuestion("");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void send(question);
  };

  return (
    <Sheet open={open} onOpenChange={(value) => !value && onClose()}>
      <SheetContent className="flex w-[460px] max-w-[94vw] flex-col border-line bg-[#080c16]/95 backdrop-blur-xl sm:max-w-lg">
        <SheetHeader>
          <SheetTitle className="flex items-center gap-2 font-heading">
            <MessageCircleQuestion className="size-4 text-cyan-300" aria-hidden /> Ask the Twin
          </SheetTitle>
          <SheetDescription>
            Answers come only from the twin&apos;s own computations for your session; every number is checked against them.
          </SheetDescription>
        </SheetHeader>
        <div className="flex min-h-0 flex-1 flex-col gap-3 px-4 pb-4">
          {status.data && (
            <p className="rounded-md border border-line bg-white/[0.02] px-2.5 py-1.5 text-[11px] text-muted-foreground" data-testid="assistant-mode">
              {status.data.model_configured ? `Language model: ${status.data.model} on ${status.data.provider}. ` : ""}
              {status.data.note}
            </p>
          )}
          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-1" aria-live="polite" tabIndex={0} role="log" aria-label="Conversation with the twin">
            {answers.length === 0 && (
              <div className="space-y-2">
                <p className="text-xs text-muted-foreground">Try one of these:</p>
                <div className="flex flex-wrap gap-1.5">
                  {suggestions.map((suggestion) => (
                    <Button key={suggestion} size="sm" variant="outline" className="h-auto py-1 text-xs" onClick={() => void send(suggestion)} disabled={busy}>
                      {suggestion}
                    </Button>
                  ))}
                </div>
              </div>
            )}
            {answers.map((answer, index) => (
              <div key={`${answer.question}-${index}`} className="space-y-1.5" data-testid="assistant-answer">
                <p className="ml-auto w-fit max-w-[85%] rounded-lg bg-causal/15 px-2.5 py-1.5 text-xs text-cyan-50">{answer.question}</p>
                <div className="max-w-[95%] rounded-lg border border-line bg-white/[0.03] px-2.5 py-2 text-xs leading-relaxed text-slate-200">
                  <p>{answer.answer}</p>
                  <p className="mt-1.5 text-[10px] uppercase tracking-wider text-muted-foreground">
                    {answer.source === "model" ? `Language model${answer.model ? ` (${answer.model})` : ""}, grounded in the tool results` : "Template answer"}
                  </p>
                  {answer.note && <p className="mt-1 text-[11px] text-amber-200">{answer.note}</p>}
                  <ToolCalls answer={answer} />
                </div>
              </div>
            ))}
            {busy && <p className="text-xs text-muted-foreground">Asking the twin...</p>}
            {error && <p className="text-xs text-rose-200">{error}</p>}
          </div>
          <form onSubmit={submit} className="flex items-center gap-2">
            <label htmlFor="assistant-question" className="sr-only">
              Your question
            </label>
            <input
              id="assistant-question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              maxLength={500}
              placeholder="For example: What if I cut load by 10%?"
              className="h-9 flex-1 rounded-md border border-line bg-white/[0.03] px-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-causal/50"
            />
            <Button type="submit" size="sm" disabled={busy || !question.trim()} aria-label="Ask">
              <Send aria-hidden />
            </Button>
          </form>
        </div>
      </SheetContent>
    </Sheet>
  );
}
