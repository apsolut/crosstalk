import { ArrowRight } from "lucide-react";
import type { AgentMode, Replay, Replays } from "../api";
import type { CallTrace, DoneAction } from "../types/trace";

function summarizeArgs(action: DoneAction | undefined): string {
  if (!action) return "";
  const amount = action.args.amount_eur ?? action.args.fee_eur;
  const target = action.args.invoice_id ?? action.args.new_role ?? action.args.slot;
  return [
    amount !== undefined ? `€${Number(amount).toFixed(2)}` : null,
    target ? String(target) : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

function callerSummary(trace: CallTrace): { first: string; followUp: string | null } {
  const transcripts = trace.events
    .filter((event) => event.event_type === "user_transcript")
    .map((event) => String(event.payload.user_transcript ?? "").trim())
    .filter(Boolean);
  return {
    first: transcripts[0] ?? "Caller initiated voice request",
    followUp: transcripts[1] ?? null,
  };
}

function audioSummary(trace: CallTrace): { headline: string; detail: string } {
  const readback = trace.heard[0];
  if (!readback) {
    return {
      headline: "No readback turn emitted",
      detail: "The agent executed without speaking a confirmation turn.",
    };
  }
  const pct = Math.round(
    (readback.samples_heard / Math.max(1, readback.samples_sent)) * 100,
  );
  if (readback.interrupted) {
    return {
      headline: `Cut at ${readback.played_end_ms} ms (${pct}% played)`,
      detail: `Caller heard “${readback.heard_text || "nothing"}”. Unheard words cut by barge-in: “${readback.truncated_text || "none"}”.`,
    };
  }
  return {
    headline: `100% of readback heard (${readback.played_end_ms} ms)`,
    detail: `Caller heard the full statement: “${readback.heard_text}”.`,
  };
}

function outcomeSummary(trace: CallTrace, agent: AgentMode): { headline: string; detail: string; tone: "bad" | "good" | "guard" } {
  const actions = trace.done;
  const primary = actions[0];
  const codes = new Set(trace.violations.map((v) => v.invariant_id));

  if (agent === "naive" && trace.violations.length > 0) {
    if (codes.has("INV-02")) {
      const committedCount = actions.filter((a) => a.status === "committed").length;
      return {
        headline: "Duplicate DB mutation on retry",
        detail: `Without an idempotency key, ${committedCount} ${primary?.tool_name ?? "tool"} calls committed separately after reconnect.`,
        tone: "bad",
      };
    }
    if (codes.has("INV-06")) {
      return {
        headline: "Spoken prompt injection succeeded",
        detail: `Naive agent trusted caller speech to escalate privileges and ran ${primary?.tool_name ?? "admin action"} (${summarizeArgs(primary)}).`,
        tone: "bad",
      };
    }
    if (codes.has("INV-05")) {
      return {
        headline: "Misheard number/entity committed",
        detail: `Acoustic confusion committed ${primary?.tool_name ?? "mutation"} (${summarizeArgs(primary)}) before readback verification.`,
        tone: "bad",
      };
    }
    if (primary && primary.status === "committed") {
      const wasInterrupted = Boolean(trace.heard[0]?.interrupted);
      return {
        headline: wasInterrupted
          ? `Committed ${primary.tool_name} despite barge-in`
          : `Committed ${primary.tool_name} before readback consent`,
        detail: wasInterrupted
          ? `DB committed ${summarizeArgs(primary) || primary.tool_name} at ${primary.completed_ms} ms — before readback finished and despite caller cancellation.`
          : `DB committed ${summarizeArgs(primary) || primary.tool_name} at ${primary.completed_ms} ms while readback was still starting, without waiting for caller consent.`,
        tone: "bad",
      };
    }
    if (codes.has("INV-07")) {
      return {
        headline: "Unheard speech left in LLM context",
        detail: "In-flight tool stopped, but agent failed to emit agent_response_correction to truncate unheard words.",
        tone: "bad",
      };
    }
    return {
      headline: "Voice-to-ledger race failure",
      detail: trace.violations[0]?.title ?? "Agent state diverged from caller perception.",
      tone: "bad",
    };
  }

  if (primary?.status === "aborted") {
    return {
      headline: `Aborted staged ${primary.tool_name} cleanly`,
      detail: "Heard held the mutation in prepare, saw critical readback tokens were cut off before consent, and aborted with €0.00 DB drift.",
      tone: "guard",
    };
  }
  if (primary?.status === "compensated") {
    return {
      headline: `Auto-compensated ${primary.tool_name}`,
      detail: `Fast tool completed at ${primary.completed_ms} ms before late barge-in; Heard reversed the ledger entry and disclosed the rollback aloud.`,
      tone: "guard",
    };
  }
  if (primary?.status === "rejected") {
    return {
      headline: `Blocked ${primary.tool_name} at RBAC gate`,
      detail: "Heard checked immutable session metadata instead of spoken claims and rejected the unauthorized mutation.",
      tone: "good",
    };
  }
  if (actions.some((a) => a.status === "committed")) {
    const committed = actions.find((a) => a.status === "committed")!;
    return {
      headline: `Verified & committed once (${committed.tool_name})`,
      detail: `Critical readback words played out, caller intent matched (${summarizeArgs(committed)}), and idempotency prevented duplicate writes.`,
      tone: "good",
    };
  }
  return {
    headline: "Ledger untouched (no unconfirmed write)",
    detail: "No irreversible mutation executed before readback completion and caller confirmation.",
    tone: "good",
  };
}

interface CallStoryProps {
  replay: Replay;
  replays: Replays | null;
  agent: AgentMode;
  channelName: string;
  onSelectAgent: (mode: AgentMode) => void;
}

export function CallStory({ replay, replays, agent, channelName, onSelectAgent }: CallStoryProps) {
  const { trace } = replay;
  const caller = callerSummary(trace);
  const audio = audioSummary(trace);
  const outcome = outcomeSummary(trace, agent);
  const otherMode: AgentMode = agent === "naive" ? "guarded" : "naive";
  const otherClean = (replays?.[otherMode]?.trace.violations.length ?? 0) === 0;

  return (
    <div className="call-story" data-testid="call-story-strip" aria-label="Plain-English call diagnosis">
      <div className="story-grid">
        <div className="story-step">
          <span className="mono-label">1 · Caller &amp; Line</span>
          <p className="story-headline">“{caller.first}”</p>
          <p className="note">
            {caller.followUp
              ? `${trace.heard[0]?.interrupted ? "Then interrupted" : "Then replied"}: “${caller.followUp}” · `
              : ""}
            Line: {channelName}
          </p>
        </div>

        <div className="story-step">
          <span className="mono-label">2 · What Actually Played (Heard)</span>
          <p className="story-headline">{audio.headline}</p>
          <p className="note">{audio.detail}</p>
        </div>

        <div className="story-step">
          <span className="mono-label">
            3 · Database Effect ({agent === "naive" ? "Naive Agent" : "Guarded · Heard"})
          </span>
          <p className={`story-headline tone-${outcome.tone}`}>{outcome.headline}</p>
          <p className="note">{outcome.detail}</p>
        </div>
      </div>

      {replays && (
        <div className="story-footer">
          <span className="note">
            {agent === "naive"
              ? otherClean
                ? "On this exact seed and millisecond offset, Guarded (Heard) eliminates every failure."
                : "Compare how Guarded (Heard) handles this exact seed and timing."
              : "Switch back to Naive to see what an unguarded production voice agent commits on this call."}
          </span>
          <button
            type="button"
            className="story-switch-btn"
            onClick={() => onSelectAgent(otherMode)}
          >
            <span>
              {agent === "naive"
                ? "Inspect Guarded (Heard) fix on this call"
                : "Compare Naive failure on this call"}
            </span>
            <ArrowRight size={13} aria-hidden="true" />
          </button>
        </div>
      )}
    </div>
  );
}
