import type { CallTrace } from "./types/trace";

export type AgentMode = CallTrace["agent_mode"];
export type Outcome = "violation" | "guarded_aborted" | "compensated" | "clean";

/** Everything that identifies a call, except which agent answers it. */
export interface Position {
  scenario_id: string;
  channel_profile: string;
  barge_in_offset_ms: number;
  tool_latency_ms: number;
  seed: number;
}

export interface Scenario {
  id: string;
  title: string;
  description: string;
}

export interface SweepCell {
  seed: number;
  barge_in_offset_ms: number;
  tool_latency_ms: number;
  outcome: Outcome;
  violation_ids: string[];
  heard_ratio: number;
}

export interface Sweep {
  barge_offsets_ms: number[];
  tool_latencies_ms: number[];
  total_cells: number;
  violation_cells: number;
  cells: SweepCell[];
}

export type Sweeps = Record<AgentMode, Sweep>;

export type Frame = { type: string } & Record<string, unknown>;

export interface Replay {
  trace: CallTrace;
  elevenlabs_frames: Frame[];
  wav_url: string | null;
}

export type Replays = Record<AgentMode, Replay>;

export interface MutantMatrix {
  total: number;
  killed: number;
  invariants_covered: string[];
  mutants: {
    mutant_id: string;
    description: string;
    expected_invariant: string;
    observed_invariants: string[];
    killed: boolean;
  }[];
}

type ShrinkCall = Omit<Position, "scenario_id" | "seed">;

export interface ShrinkResult {
  seed: number;
  invariant_id: string;
  reproducible: boolean;
  original: ShrinkCall;
  shrunk: ShrinkCall;
}

/** A replay whose events and frames are positions in the bundle's tables. */
interface BundledReplay {
  trace: Omit<CallTrace, "events"> & { events: number[] };
  elevenlabs_frames: number[];
  wav_url: string | null;
}

/** Written by `python -m crosstalk.studio_bundle`. */
export interface Bundle {
  scenarios: Scenario[];
  sweeps: Record<string, Sweeps>;
  pstn_sweeps?: Record<string, Sweeps>;
  mutants: MutantMatrix;
  featured: Position;
  slider: { tool_latency_ms: number; seed: number; step_ms: number };
  events: CallTrace["events"];
  frames: Frame[];
  replays: Record<string, BundledReplay>;
}

/** The server cannot be reached. A refused request (4xx) is an ordinary `Error`. */
export class Unreachable extends Error {}

async function request<T>(path: string, signal?: AbortSignal, body?: object): Promise<T> {
  const init: RequestInit = { signal };
  if (body) {
    init.method = "POST";
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    // Network failures and aborted fetches mean the backend is unreachable.
    throw new Unreachable(`${path}: ${String(error)}`);
  }
  if (response.status >= 500) throw new Unreachable(`${path}: HTTP ${response.status}`);
  if (!response.ok) {
    let detail: unknown;
    try {
      const errBody = (await response.json()) as { detail?: unknown };
      detail = errBody?.detail;
    } catch {
      detail = undefined;
    }
    throw new Error(typeof detail === "string" ? detail : `${path}: HTTP ${response.status}`);
  }
  let answer: unknown;
  try {
    answer = await response.json();
  } catch (error) {
    // Static hosts answering 200 HTML for /api/* mean no API backend is mounted.
    throw new Unreachable(`${path}: ${String(error)}`);
  }
  return answer as T;
}

/** Where the Studio gets its data. `null` means that the offline bundle does not hold it. */
export interface Source {
  bundle: Bundle | null;
  scenarios(signal: AbortSignal): Promise<Scenario[]>;
  sweeps(scenarioId: string, channel: string, signal: AbortSignal): Promise<Sweeps | null>;
  replays(position: Position, signal: AbortSignal): Promise<Replays | null>;
  mutants(signal: AbortSignal): Promise<MutantMatrix>;
}

/** Every request waits for the first answer, so that a missing server is asked only once. */
export function connectLive(): Source {
  let first: Promise<Scenario[]> | undefined;
  const scenarios = () =>
    (first ??= request<{ scenarios: Scenario[] }>("/api/scenarios").then(
      (answer) => answer.scenarios,
    ));
  return {
    bundle: null,
    scenarios,
    sweeps: async (scenario_id, channel_profile, signal) => {
      await scenarios();
      return request<Sweeps>("/api/sweep", signal, { scenario_id, channel_profile });
    },
    replays: async (position, signal) => {
      await scenarios();
      const [naive, guarded] = await Promise.all(
        (["naive", "guarded"] as const).map((agent_mode) =>
          request<Replay>("/api/replay", signal, { ...position, agent_mode }),
        ),
      );
      return { naive: naive!, guarded: guarded! };
    },
    mutants: async (signal) => {
      await scenarios();
      return request<MutantMatrix>("/api/mutants", signal);
    },
  };
}

export const requestShrink = (scenario_id: string, signal: AbortSignal) =>
  request<ShrinkResult>("/api/shrink", signal, { scenario_id });

export function bundledReplays(bundle: Bundle, position: Position): Replays | null {
  const { scenario_id, channel_profile, barge_in_offset_ms, tool_latency_ms, seed } = position;
  const call = `${barge_in_offset_ms}:${tool_latency_ms}:${seed}`;
  const prefix =
    scenario_id === bundle.featured.scenario_id &&
    channel_profile === bundle.featured.channel_profile
      ? ""
      : `${scenario_id}:${channel_profile}:`;
  const naive = bundle.replays[`${prefix}naive:${call}`];
  const guarded = bundle.replays[`${prefix}guarded:${call}`];
  if (!naive || !guarded) return null;
  const expand = ({ trace, elevenlabs_frames, wav_url }: BundledReplay): Replay => ({
    trace: { ...trace, events: trace.events.map((index) => bundle.events[index]!) },
    elevenlabs_frames: elevenlabs_frames.map((index) => bundle.frames[index]!),
    wav_url,
  });
  return { naive: expand(naive), guarded: expand(guarded) };
}

export async function loadOfflineSource(): Promise<Source & { bundle: Bundle }> {
  // Loaded only when needed: it is more than a megabyte.
  const bundle = (await import("./data/fallback.json")).default as unknown as Bundle;
  return {
    bundle,
    scenarios: async () => bundle.scenarios,
    sweeps: async (scenarioId, channel) => {
      if (channel === bundle.featured.channel_profile) return bundle.sweeps[scenarioId] || null;
      if (channel === "pstn_8khz_mulaw") return bundle.pstn_sweeps?.[scenarioId] || null;
      return null;
    },
    replays: async (position) => bundledReplays(bundle, position),
    mutants: async () => bundle.mutants,
  };
}
