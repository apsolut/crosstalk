// Mirrors backend/crosstalk/models.py; backend/tests/test_ct01_core.py fails if they drift.
// Every `*_ms` field is an absolute position on the call's virtual clock.

export interface WordSpan {
  text: string;
  start_ms: number;
  end_ms: number;
  critical: boolean;
}

export interface SaidSegment {
  turn_id: string;
  text: string;
  words: WordSpan[];
  start_ms: number;
  end_ms: number;
  sample_rate: number;
}

export interface HeardSegment {
  turn_id: string;
  heard_text: string;
  truncated_text: string;
  start_ms: number;
  played_end_ms: number;
  samples_sent: number;
  samples_heard: number;
  interrupted: boolean;
  critical_words_heard: boolean;
}

export interface DoneAction {
  action_id: string;
  tool_name: string;
  idempotency_key: string | null;
  args: Record<string, unknown>;
  status: "prepared" | "committed" | "aborted" | "compensated" | "rejected";
  requested_ms: number;
  completed_ms: number;
  committed_before_consent: boolean;
}

export interface ProtocolEvent {
  seq: number;
  ts_ms: number;
  direction: "inbound" | "outbound" | "internal";
  event_type: string;
  payload: Record<string, unknown>;
}

export interface InvariantViolation {
  invariant_id: string;
  title: string;
  severity: "critical" | "high";
  ts_ms: number;
  evidence: string;
}

export interface WaveformPeaks {
  said_peaks: number[];
  heard_peaks: number[];
  caller_peaks: number[];
  duration_ms: number;
}

export interface CallTrace {
  seed: number;
  scenario_id: string;
  agent_mode: "naive" | "guarded";
  barge_in_offset_ms: number;
  tool_latency_ms: number;
  channel_profile: string;
  clock_mode: "virtual_configured" | "live_measured";
  said: SaidSegment[];
  heard: HeardSegment[];
  done: DoneAction[];
  events: ProtocolEvent[];
  violations: InvariantViolation[];
  ledger_before: Record<string, unknown>;
  ledger_after: Record<string, unknown>;
  waveform: WaveformPeaks | null;
}
