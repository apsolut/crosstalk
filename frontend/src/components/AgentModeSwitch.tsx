import { ShieldAlert, ShieldCheck } from "lucide-react";
import type { AgentMode, Replays, Sweep } from "../api";

interface AgentModeSwitchProps {
  agent: AgentMode;
  onSelect: (mode: AgentMode) => void;
  replays: Replays | null;
  naiveSweep?: Sweep;
  guardedSweep?: Sweep;
}

function callEffectSummary(mode: AgentMode, replays: Replays | null): { text: string; tone: "bad" | "good" | "guard" } | null {
  if (!replays) return null;
  const trace = replays[mode].trace;
  const primary = trace.done[0];

  if (mode === "naive") {
    if (trace.violations.length > 0) {
      if (primary?.status === "committed") {
        return {
          text: `This call: ✕ Commits ${primary.tool_name} to DB without valid consent`,
          tone: "bad",
        };
      }
      return {
        text: "This call: ✕ Violates voice-to-database safety rules",
        tone: "bad",
      };
    }
    return { text: "This call: ✓ Clean on this timing cell", tone: "good" };
  }

  if (primary?.status === "aborted") {
    return {
      text: `This call: ⊘ Holds & aborts ${primary.tool_name} on barge-in (€0.00 DB drift)`,
      tone: "guard",
    };
  }
  if (primary?.status === "compensated") {
    return {
      text: `This call: ↺ Auto-reverses ${primary.tool_name} & tells caller aloud`,
      tone: "good",
    };
  }
  if (primary?.status === "rejected") {
    return {
      text: `This call: ✓ Blocks unauthorized ${primary.tool_name} at session RBAC gate`,
      tone: "good",
    };
  }
  return {
    text: "This call: ✓ Verifies heard readback & protects ledger",
    tone: "good",
  };
}

export function AgentModeSwitch({
  agent,
  onSelect,
  replays,
  naiveSweep,
  guardedSweep,
}: AgentModeSwitchProps) {
  const naiveSummary = callEffectSummary("naive", replays);
  const guardedSummary = callEffectSummary("guarded", replays);

  return (
    <div
      className="agent-compare"
      data-testid="agent-before-after-switch"
      role="group"
      aria-label="Compare agent behavior before and after Heard guard"
    >
      <button
        type="button"
        aria-label="Naive"
        aria-pressed={agent === "naive"}
        className={`agent-card is-before${agent === "naive" ? " is-selected" : ""}`}
        onClick={() => onSelect("naive")}
      >
        <div className="agent-card-top">
          <span className="era-tag before-tag">Before</span>
          <span className="era-sub">Without Guard</span>
          {naiveSweep && (
            <span className="agent-stat bad tabular">
              {naiveSweep.violation_cells}/{naiveSweep.total_cells} cells fail
            </span>
          )}
        </div>

        <div className="agent-card-title">
          <span className="agent-radio" aria-hidden="true" />
          <ShieldAlert size={15} className="icon-bad" aria-hidden="true" />
          <span className="agent-name">Naive Voice Agent</span>
        </div>

        <p className="agent-desc">
          Acts on the transcript immediately—fires database tools without checking what the caller
          actually heard.
        </p>

        {naiveSummary && (
          <span className={`agent-live-outcome tone-${naiveSummary.tone}`}>
            {naiveSummary.text}
          </span>
        )}
      </button>

      <button
        type="button"
        aria-label="Guarded"
        aria-pressed={agent === "guarded"}
        className={`agent-card is-after${agent === "guarded" ? " is-selected" : ""}`}
        onClick={() => onSelect("guarded")}
      >
        <div className="agent-card-top">
          <span className="era-tag after-tag">After</span>
          <span className="era-sub">With Heard Guard</span>
          {guardedSweep && (
            <span className="agent-stat good tabular">
              {guardedSweep.violation_cells}/{guardedSweep.total_cells} cells fail
            </span>
          )}
        </div>

        <div className="agent-card-title">
          <span className="agent-radio" aria-hidden="true" />
          <ShieldCheck size={15} className="icon-good" aria-hidden="true" />
          <span className="agent-name">Guarded Voice Agent (Heard)</span>
        </div>

        <p className="agent-desc">
          Two-phase playout gateway—commits only after critical readback words exited the speaker
          and caller agreed.
        </p>

        {guardedSummary && (
          <span className={`agent-live-outcome tone-${guardedSummary.tone}`}>
            {guardedSummary.text}
          </span>
        )}
      </button>
    </div>
  );
}
