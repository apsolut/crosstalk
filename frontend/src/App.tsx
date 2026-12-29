import { BookOpen, Clock, SlidersHorizontal } from "lucide-react";
import { useEffect, useRef, useState, type DependencyList } from "react";
import {
  bundledReplays,
  connectLive,
  loadOfflineSource,
  requestShrink,
  Unreachable,
  type AgentMode,
  type Bundle,
  type Position,
  type Replay,
  type Replays,
  type ShrinkResult,
  type Source,
} from "./api";
import { AgentModeSwitch } from "./components/AgentModeSwitch";
import { AudioDeck, type VoiceDiffPreset } from "./components/AudioDeck";
import { CallStory } from "./components/CallStory";
import { Inspector } from "./components/Inspector";
import { LifecycleLab } from "./components/LifecycleLab";
import { ProjectBrief } from "./components/ProjectBrief";
import { RaceMap } from "./components/RaceMap";
import { StudioFooter, type StudioView } from "./components/StudioFooter";
import { ThreeTimeline } from "./components/ThreeTimeline";

/** The first cell of the Race Map; the offline bundle features the same call. */
const START: Position = {
  scenario_id: "haper-refund-bargein",
  channel_profile: "clean",
  barge_in_offset_ms: 450,
  tool_latency_ms: 150,
  seed: 100,
};

const CHANNELS = [
  ["clean", "Clean"],
  ["pstn_8khz_mulaw", "Phone line, 8 kHz µ-law"],
  ["cafe_babble_10db", "Café babble, 10 dB"],
  ["packet_burst_loss", "Packet burst loss"],
] as const;

const AGENTS: [AgentMode, string][] = [
  ["naive", "Naive"],
  ["guarded", "Guarded"],
];

const violationIds = (replay: Replay) => [
  ...new Set(replay.trace.violations.map((violation) => violation.invariant_id)),
];

interface Load<T> {
  /** The latest answer. Until `settled` it belongs to earlier `deps`. */
  value: T | undefined;
  settled: boolean;
  refused: boolean;
}

/** A load that was replaced by a newer one is aborted, and its answer ignored. */
function useLoad<T>(
  load: (signal: AbortSignal) => Promise<T>,
  onError: (error: unknown) => void,
  deps: DependencyList,
): Load<T> {
  const [latest, setLatest] = useState<{ deps: DependencyList; value?: T; refused: boolean }>();
  useEffect(() => {
    const { signal, abort } = abortable();
    load(signal).then(
      (value) => {
        if (!signal.aborted) setLatest({ deps, value, refused: false });
      },
      (error: unknown) => {
        if (signal.aborted) return;
        if (!(error instanceof Unreachable)) setLatest({ deps, refused: true });
        onError(error);
      },
    );
    return abort;
  }, deps);
  const settled = latest !== undefined && latest.deps.every((dep, index) => dep === deps[index]);
  return { value: latest?.value, settled, refused: settled && latest.refused };
}

function abortable() {
  const controller = new AbortController();
  return { signal: controller.signal, abort: () => controller.abort() };
}

export function App() {
  const [source, setSource] = useState<Source>(connectLive);
  const [position, setPosition] = useState(START);
  const [agent, setAgent] = useState<AgentMode>("naive");
  const [view, setView] = useState<StudioView>("workbench");
  const [error, setError] = useState<string | null>(null);
  const [shrinking, setShrinking] = useState(false);
  const [shrunk, setShrunk] = useState<{ position: Position; result: ShrinkResult } | null>(null);
  const wentOffline = useRef(false);
  const abortShrink = useRef(() => {});

  const { bundle } = source;
  const { scenario_id: scenarioId, channel_profile: channel } = position;

  const onError = async (failure: unknown) => {
    if (!(failure instanceof Unreachable)) {
      setError(failure instanceof Error ? failure.message : String(failure));
      return;
    }
    if (wentOffline.current) return;
    wentOffline.current = true;
    const offline = await loadOfflineSource();
    setPosition((current) =>
      bundledReplays(offline.bundle, current) ? current : offline.bundle.featured,
    );
    setSource(offline);
  };

  const { value: scenarios } = useLoad((signal) => source.scenarios(signal), onError, [source]);
  const matrix = useLoad((signal) => source.mutants(signal), onError, [source]);
  const map = useLoad(
    (signal) => source.sweeps(scenarioId, channel, signal),
    onError,
    [source, scenarioId, channel],
  );
  const call = useLoad(
    (signal) => source.replays(position, signal),
    onError,
    [source, position],
  );

  useEffect(() => () => abortShrink.current(), []);

  const go = (next: Position) => {
    abortShrink.current();
    setShrinking(false);
    setError(null);
    setPosition(next);
  };

  const shrink = async () => {
    abortShrink.current();
    const { signal, abort } = abortable();
    abortShrink.current = abort;
    setShrinking(true);
    setError(null);
    try {
      const result = await requestShrink(scenarioId, signal);
      if (signal.aborted) return;
      const next = { scenario_id: scenarioId, seed: result.seed, ...result.shrunk };
      go(next);
      setAgent("naive");
      setShrunk({ position: next, result });
    } catch (failure) {
      if (signal.aborted) return;
      setShrinking(false);
      await onError(failure);
    }
  };

  const sweep = map.settled ? map.value?.[agent] : undefined;
  const replays = call.value ?? null;
  const replay = replays?.[agent] ?? null;
  const busy = !call.settled;
  const scenario = scenarios?.find(({ id }) => id === scenarioId);
  const ids = replay ? violationIds(replay) : [];
  const violationCount = replay?.trace.violations.length ?? 0;

  const openScenarioFromBrief = (nextScenarioId: string) => {
    go({
      ...START,
      scenario_id: nextScenarioId,
      channel_profile:
        nextScenarioId === "haper-number-homophone" &&
        (bundle === null || Boolean(bundle.pstn_sweeps?.["haper-number-homophone"]))
          ? "pstn_8khz_mulaw"
          : START.channel_profile,
    });
    setAgent("naive");
    setView("workbench");
  };

  return (
    <div className="studio">
      <header className="topbar">
        <div className="brand-block">
          <span className="mono-label">Crosstalk · Full-Duplex Voice Debugger</span>
          <h1>said ≠ heard ≠ done</h1>
          <p className="topbar-sub">
            Inspect what happens when a voice agent’s database tool commits before the caller
            actually hears the readback—or right as they barge in.
          </p>
        </div>

        <div className="topbar-right">
          <nav className="view-nav" aria-label="Studio pages">
            <button
              type="button"
              aria-pressed={view === "workbench"}
              onClick={() => setView("workbench")}
            >
              <SlidersHorizontal size={14} aria-hidden="true" />
              <span>Live Workbench</span>
            </button>
            <button
              type="button"
              aria-pressed={view === "lifecycle"}
              onClick={() => setView("lifecycle")}
            >
              <Clock size={14} aria-hidden="true" />
              <span>Lifecycle &amp; Callback Lab</span>
            </button>
            <button
              type="button"
              aria-pressed={view === "brief"}
              onClick={() => setView("brief")}
            >
              <BookOpen size={14} aria-hidden="true" />
              <span>What We Achieved</span>
            </button>
          </nav>

          <div className="badges">
            {bundle && <span className="badge offline">Offline bundle</span>}
            <span className="badge">Virtual clock: times are configured, not measured</span>
          </div>
        </div>
      </header>

      {view === "brief" ? (
        <ProjectBrief
          scenarios={scenarios}
          onOpenScenario={openScenarioFromBrief}
          onBackToWorkbench={() => setView("workbench")}
          onOpenLifecycleLab={() => setView("lifecycle")}
        />
      ) : view === "lifecycle" ? (
        <LifecycleLab />
      ) : (
        <main className="workbench">
          <nav className="rail" aria-label="Call setup">
            <section>
              <h2>Scenario</h2>
              <div className="scenarios">
                {scenarios?.map(({ id, title }) => (
                  <button
                    key={id}
                    type="button"
                    aria-pressed={id === scenarioId}
                    onClick={() => {
                      const nextChannel =
                        bundle !== null
                          ? id === "haper-number-homophone" &&
                            bundle.pstn_sweeps?.["haper-number-homophone"]
                            ? "pstn_8khz_mulaw"
                            : bundle.featured.channel_profile
                          : position.channel_profile;
                      const onGrid = [450, 750, 1050, 1350, 1750, 2250].includes(
                        position.barge_in_offset_ms,
                      );
                      go({
                        ...(onGrid ? position : START),
                        scenario_id: id,
                        channel_profile: nextChannel,
                      });
                    }}
                  >
                    {title}
                  </button>
                ))}
              </div>
              {scenario && <p className="note">{scenario.description}</p>}
            </section>

            <section>
              <h2>
                <label htmlFor="channel">Channel</label>
              </h2>
              <select
                id="channel"
                value={channel}
                onChange={(event) => go({ ...position, channel_profile: event.target.value })}
              >
                {CHANNELS.map(([value, label]) => {
                  const offlineAllowed =
                    value === bundle?.featured.channel_profile ||
                    (value === "pstn_8khz_mulaw" &&
                      Boolean(bundle?.pstn_sweeps?.[scenarioId]));
                  return (
                    <option
                      key={value}
                      value={value}
                      disabled={bundle !== null && !offlineAllowed}
                    >
                      {label}
                    </option>
                  );
                })}
              </select>
              {bundle && <p className="note">Other channels need the server.</p>}
            </section>

            <section>
              <h2>Smallest failure</h2>
              <button
                type="button"
                className="primary"
                disabled={bundle !== null || shrinking}
                onClick={() => void shrink()}
              >
                {shrinking ? "Shrinking…" : "Shrink a failure"}
              </button>
              {bundle ? (
                <p className="note">Shrinking needs the server.</p>
              ) : shrunk?.position === position ? (
                <ShrinkNote result={shrunk.result} />
              ) : (
                <p className="note">Finds a failing call and reduces it to the least that still fails.</p>
              )}
            </section>

            <section className="rail-about">
              <span className="mono-label">Architecture &amp; Proof</span>
              <p className="note">
                New here? Read how the two-phase Heard gateway eliminates all 36 race failures and
                kills 8/8 fault mutants.
              </p>
              <button type="button" className="rail-about-btn" onClick={() => setView("brief")}>
                <BookOpen size={14} aria-hidden="true" />
                <span>Read What We Achieved</span>
              </button>
            </section>

            {bundle && (
              <p className="note">The server cannot be reached. Reload the page to try again.</p>
            )}
          </nav>

          <div className="centre">
            {error !== null && (
              <p className="error" role="alert">
                The server refused the request: {error}
              </p>
            )}

            <section className="card" aria-label="Call" aria-busy={busy}>
              <header>
                <div>
                  <span className="mono-label">
                    1 · Compare Voice Agent Behavior &amp; Play Recording
                  </span>
                  <h2>
                    {(replay &&
                      scenarios?.find(({ id }) => id === replay.trace.scenario_id)?.title) ??
                      "Call"}
                  </h2>
                </div>
                {replay && (
                  <span className="note tabular">
                    barge-in {replay.trace.barge_in_offset_ms} ms · latency{" "}
                    {replay.trace.tool_latency_ms} ms · seed {replay.trace.seed}
                  </span>
                )}
              </header>

              <AgentModeSwitch
                agent={agent}
                onSelect={setAgent}
                replays={replays}
                naiveSweep={map.settled ? map.value?.naive : undefined}
                guardedSweep={map.settled ? map.value?.guarded : undefined}
              />

              <p className="verdict" aria-live="polite">
                {replay && (
                  <span className={ids.length > 0 ? "bad" : "good"}>
                    {ids.length > 0
                      ? `✕ ${violationCount} ${violationCount === 1 ? "violation" : "violations"}: ${ids.join(", ")}`
                      : "✓ No invariant broken"}
                  </span>
                )}
              </p>
              {replay ? (
                <CallPlayer
                  key={replay.wav_url ?? "no audio"}
                  replay={replay}
                  replays={replays}
                  agent={agent}
                  channelName={channelLabel(replay.trace.channel_profile)}
                  featured={bundle?.featured ?? null}
                  offline={bundle !== null}
                  onSelectAgent={setAgent}
                  onSelectPreset={(preset) => {
                    go(preset.position);
                    setAgent(preset.agent);
                  }}
                />
              ) : (
                <p className="note">
                  {busy
                    ? "Loading the call…"
                    : call.refused
                      ? "The server refused this call."
                      : "The offline bundle has no replays of this scenario. They need the server."}
                </p>
              )}
            </section>

            <Forkline
              position={position}
              agent={agent}
              replays={replays}
              bundle={bundle}
              busy={busy}
              onNudge={(offset) =>
                go({
                  ...position,
                  barge_in_offset_ms: offset,
                  seed: bundle?.slider.seed ?? position.seed,
                })
              }
            />

            <section className="card" aria-label="Race Map of the scenario">
              <header>
                <div>
                  <span className="mono-label">3 · All 36 Timing Variations of This Phone Call</span>
                  <h2>Race Map</h2>
                </div>
                {sweep && (
                  <span className="note tabular">
                    {sweep.violation_cells} of {sweep.total_cells} calls violate an invariant
                  </span>
                )}
              </header>
              <p className="note">
                Runs this exact scenario 36 times across caller barge-in timing (rows, ms) ×
                database tool latency (columns, ms). Red (✕) = DB corrupted or caller misled; Amber
                (⊘/↺) = Guarded safely aborted or reversed; Green (✓) = clean. Click any cell to
                load that phone call into the player above.
              </p>
              {sweep ? (
                <RaceMap
                  sweep={sweep}
                  position={position}
                  isAvailable={(cell) =>
                    bundle === null ||
                    bundledReplays(bundle, { ...position, ...pick(cell) }) !== null
                  }
                  onSelect={(cell) => go({ ...position, ...pick(cell) })}
                />
              ) : (
                <p className="note race-map-loading">
                  {map.refused ? "The Race Map could not be loaded." : "Loading the Race Map…"}
                </p>
              )}
            </section>
          </div>

          <Inspector replay={replay} matrix={matrix} offline={bundle !== null} />
        </main>
      )}

      <StudioFooter view={view} onChangeView={setView} />
    </div>
  );
}

const pick = ({
  barge_in_offset_ms,
  tool_latency_ms,
  seed,
}: Omit<Position, "scenario_id" | "channel_profile">) => ({
  barge_in_offset_ms,
  tool_latency_ms,
  seed,
});

const channelLabel = (channel: string) =>
  CHANNELS.find(([value]) => value === channel)?.[1] ?? channel;

function ShrinkNote({
  result: { invariant_id, original, shrunk, reproducible },
}: {
  result: ShrinkResult;
}) {
  return (
    <p className="note" role="status">
      {invariant_id} still fires with barge-in at {shrunk.barge_in_offset_ms} ms on “
      {channelLabel(shrunk.channel_profile)}”. It was found at {original.barge_in_offset_ms} ms on “
      {channelLabel(original.channel_profile)}”.{" "}
      {reproducible ? "Every replay is identical." : "Its replays differ."}
    </p>
  );
}

interface ForklineProps {
  position: Position;
  agent: AgentMode;
  replays: Replays | null;
  bundle: Bundle | null;
  busy: boolean;
  onNudge: (offsetMs: number) => void;
}

function Forkline({ position, agent, replays, bundle, busy, onNudge }: ForklineProps) {
  const offset = position.barge_in_offset_ms;
  const readback = replays?.[agent].trace.heard[0];
  let limit: string | null = null;
  if (bundle) {
    const { tool_latency_ms } = bundle.slider;
    if (position.scenario_id !== bundle.featured.scenario_id) {
      limit = "The offline data has no slider positions for this scenario.";
    } else if (position.tool_latency_ms !== tool_latency_ms) {
      limit = `The offline data has slider positions only at ${tool_latency_ms} ms latency.`;
    }
  }
  return (
    <section className="card" aria-label="Forkline">
      <header>
        <div>
          <span className="mono-label">2 · Nudge Interruption Timing on This Call</span>
          <h2>
            <label htmlFor="forkline">Forkline: move the barge-in</label>
          </h2>
        </div>
        <output className="tabular" htmlFor="forkline">
          {busy ? `Replaying at ${offset} ms…` : `${offset} ms`}
        </output>
      </header>
      <input
        id="forkline"
        data-testid="forkline-nudge-slider"
        type="range"
        min={300}
        max={2400}
        step={bundle?.slider.step_ms ?? 25}
        value={offset}
        disabled={limit !== null}
        aria-valuetext={`${offset} ms after the readback starts`}
        aria-describedby="forkline-note"
        onChange={(event) => onNudge(Number(event.target.value))}
      />
      <p id="forkline-note" className="note">
        Counted from the start of the readback, at {position.tool_latency_ms} ms tool latency.{" "}
        {limit}
      </p>
      {replays && readback && (
        <dl className="fork" aria-busy={busy}>
          <div>
            <dt>Heard</dt>
            <dd>{readback.heard_text || "nothing"}</dd>
          </div>
          <div>
            <dt>Unheard</dt>
            <dd className="dim">{readback.truncated_text || "nothing"}</dd>
          </div>
          <div className="wide">
            <dt>All critical words heard:</dt>{" "}
            <dd>{readback.critical_words_heard ? "yes" : "no"}</dd>
          </div>
          {AGENTS.map(([mode, label]) => {
            const ids = violationIds(replays[mode]);
            return (
              <div key={mode}>
                <dt>{label}</dt>
                <dd className={ids.length > 0 ? "bad" : "good"}>
                  {ids.length > 0 ? `✕ violation of ${ids.join(", ")}` : "✓ no violation"}
                </dd>
              </div>
            );
          })}
        </dl>
      )}
    </section>
  );
}

interface CallPlayerProps {
  replay: Replay;
  replays: Replays | null;
  agent: AgentMode;
  channelName: string;
  featured: Position | null;
  offline: boolean;
  onSelectAgent: (mode: AgentMode) => void;
  onSelectPreset: (preset: VoiceDiffPreset) => void;
}

function CallPlayer({
  replay,
  replays,
  agent,
  channelName,
  featured,
  offline,
  onSelectAgent,
  onSelectPreset,
}: CallPlayerProps) {
  const [playheadMs, setPlayheadMs] = useState(0);

  return (
    <>
      <AudioDeck
        replay={replay}
        replays={replays}
        agent={agent}
        featured={featured}
        offline={offline}
        onPlayheadChange={setPlayheadMs}
        onSelectAgent={onSelectAgent}
        onSelectPreset={onSelectPreset}
      />
      <CallStory
        replay={replay}
        replays={replays}
        agent={agent}
        channelName={channelName}
        onSelectAgent={onSelectAgent}
      />
      <ThreeTimeline trace={replay.trace} playheadMs={playheadMs} />
    </>
  );
}
