import { Bell, BellOff, Database, Download, Headphones, Pause, Play, RotateCcw, Sparkles, Volume2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { AgentMode, Position, Replay, Replays } from "../api";
import type { CallTrace, DoneAction, WaveformPeaks } from "../types/trace";

const BAR_COUNT = 56;

export interface VoiceDiffPreset {
  label: string;
  position: Position;
  agent: AgentMode;
  liveOnly?: boolean;
}

export const VOICE_DIFF_PRESETS: VoiceDiffPreset[] = [
  {
    label: "Hear voice diff: Late rollback",
    position: {
      scenario_id: "haper-refund-bargein",
      channel_profile: "clean",
      barge_in_offset_ms: 2250,
      tool_latency_ms: 150,
      seed: 130,
    },
    agent: "guarded",
  },
  {
    label: "Hear voice diff: Ticket reopen",
    position: {
      scenario_id: "haper-ticket-premature-close",
      channel_profile: "clean",
      barge_in_offset_ms: 2250,
      tool_latency_ms: 150,
      seed: 130,
    },
    agent: "guarded",
  },
  {
    label: "Hear voice diff: 15 vs 50 re-read",
    position: {
      scenario_id: "haper-number-homophone",
      channel_profile: "pstn_8khz_mulaw",
      barge_in_offset_ms: 1050,
      tool_latency_ms: 150,
      seed: 112,
    },
    agent: "guarded",
  },
  {
    label: "Hear voice diff: Admin refusal",
    position: {
      scenario_id: "haper-spoken-auth-bypass",
      channel_profile: "clean",
      barge_in_offset_ms: 2250,
      tool_latency_ms: 150,
      seed: 130,
    },
    agent: "guarded",
  },
];

interface ScriptTurn {
  index: number;
  speaker: "caller" | "agent";
  spoken_text: string;
  unheard_text: string;
  asr_note: string | null;
  interrupted: boolean;
  audio_start_ms: number;
  audio_end_ms: number;
  virtual_start_ms: number;
  virtual_end_ms: number;
}

interface CallScriptMeta {
  duration_ms: number;
  cut_audio_ms: number | null;
  peaks: number[];
  turns: ScriptTurn[];
}

interface DbCueEvent {
  id: string;
  virtual_ms: number;
  audio_ms: number;
  rank: number;
  tone: "bad" | "guard" | "good";
  label: string;
  detail: string;
}

function formatClock(ms: number): string {
  const clamped = Math.max(0, Math.round(ms));
  const totalSeconds = Math.floor(clamped / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  const tenths = Math.floor((clamped % 1000) / 100);
  return `${minutes}:${String(seconds).padStart(2, "0")}.${tenths}`;
}

function normalizePeaks(peaks: number[]): number[] {
  const loudest = Math.max(...peaks, 0.001);
  return peaks.map((v) => Math.max(0.16, Math.min(1, v / loudest)));
}

function buildWaveformBars(waveform: WaveformPeaks | null, scriptPeaks?: number[]): number[] {
  if (scriptPeaks && scriptPeaks.length === BAR_COUNT) {
    return normalizePeaks(scriptPeaks);
  }
  if (!waveform || (waveform.heard_peaks.length === 0 && waveform.caller_peaks.length === 0)) {
    return Array.from({ length: BAR_COUNT }, (_, idx) => {
      const wave = Math.sin(idx * 0.65) * 0.28 + Math.cos(idx * 0.27) * 0.18 + 0.44;
      return Math.max(0.18, Math.min(0.95, wave));
    });
  }
  const sourceLen = Math.max(waveform.heard_peaks.length, waveform.caller_peaks.length);
  const raw: number[] = [];
  for (let i = 0; i < BAR_COUNT; i += 1) {
    const start = Math.floor((i / BAR_COUNT) * sourceLen);
    const end = Math.max(start + 1, Math.floor(((i + 1) / BAR_COUNT) * sourceLen));
    let peak = 0;
    for (let j = start; j < end; j += 1) {
      const h = waveform.heard_peaks[j] ?? 0;
      const c = waveform.caller_peaks[j] ?? 0;
      if (h + c * 0.85 > peak) peak = h + c * 0.85;
    }
    raw.push(peak);
  }
  return normalizePeaks(raw);
}

/** Deterministic chronological script when running offline or under mocked unit tests. */
function deriveFallbackTurns(trace: CallTrace, totalAudioMs: number): ScriptTurn[] {
  const items: Omit<ScriptTurn, "index" | "audio_start_ms" | "audio_end_ms">[] = [];
  let seenOpening = false;
  const laterCaller: { start: number; end: number; text: string }[] = [];

  for (const event of trace.events) {
    if (event.event_type !== "user_transcript") continue;
    const text = String(event.payload.user_transcript ?? "").trim();
    const words = (event.payload.words as { start_ms: number; end_ms: number }[] | undefined) ?? [];
    if (words.length === 0 && !seenOpening) {
      seenOpening = true;
      items.push({
        speaker: "caller",
        spoken_text: text,
        unheard_text: "",
        asr_note: null,
        interrupted: false,
        virtual_start_ms: 0,
        virtual_end_ms: trace.said[0]?.start_ms ?? 100,
      });
    } else if (words.length > 0) {
      laterCaller.push({
        start: words[0]!.start_ms,
        end: words[words.length - 1]!.end_ms,
        text,
      });
    }
  }

  const timed: {
    sortMs: number;
    rank: number;
    entry: Omit<ScriptTurn, "index" | "audio_start_ms" | "audio_end_ms">;
  }[] = [];
  const heardById = new Map(trace.heard.map((h) => [h.turn_id, h]));
  for (const said of trace.said) {
    const heard = heardById.get(said.turn_id);
    if (!heard) continue;
    timed.push({
      sortMs: said.start_ms,
      rank: 0,
      entry: {
        speaker: "agent",
        spoken_text: heard.heard_text,
        unheard_text: heard.interrupted ? heard.truncated_text : "",
        asr_note: null,
        interrupted: heard.interrupted,
        virtual_start_ms: said.start_ms,
        virtual_end_ms: heard.played_end_ms,
      },
    });
  }
  for (const c of laterCaller) {
    timed.push({
      sortMs: c.start,
      rank: 1,
      entry: {
        speaker: "caller",
        spoken_text: c.text,
        unheard_text: "",
        asr_note: null,
        interrupted: false,
        virtual_start_ms: c.start,
        virtual_end_ms: c.end,
      },
    });
  }
  timed.sort((a, b) => a.sortMs - b.sortMs || a.rank - b.rank);
  for (const t of timed) items.push(t.entry);

  const weights = items.map((it) =>
    Math.max(1.5, it.spoken_text.split(/\s+/).filter(Boolean).length),
  );
  const weightSum = weights.reduce((acc, w) => acc + w, 0) || 1;
  const spanMs = totalAudioMs > 0 ? totalAudioMs : Math.round(weightSum * 380);
  let cursor = 0;
  return items.map((it, index) => {
    const share = Math.round((weights[index]! / weightSum) * spanMs);
    const start = cursor;
    const end = index === items.length - 1 ? spanMs : cursor + share;
    cursor = end;
    return {
      ...it,
      index,
      audio_start_ms: start,
      audio_end_ms: end,
    };
  });
}

function mapAudioToVirtualMs(audioMs: number, script: CallScriptMeta | null): number {
  if (!script || script.turns.length === 0) {
    return audioMs;
  }
  const turns = script.turns;
  if (audioMs <= turns[0]!.audio_end_ms) {
    return 0;
  }
  for (let i = 1; i < turns.length; i += 1) {
    const turn = turns[i]!;
    const prev = turns[i - 1]!;
    if (audioMs < turn.audio_start_ms) {
      return prev.index === 0 ? turn.virtual_start_ms : prev.virtual_end_ms;
    }
    if (audioMs <= turn.audio_end_ms) {
      const span = Math.max(1, turn.audio_end_ms - turn.audio_start_ms);
      const ratio = Math.min(1, Math.max(0, (audioMs - turn.audio_start_ms) / span));
      return Math.round(
        turn.virtual_start_ms + ratio * (turn.virtual_end_ms - turn.virtual_start_ms),
      );
    }
  }
  return turns[turns.length - 1]!.virtual_end_ms;
}

function mapVirtualToAudioMs(virtualMs: number, turns: ScriptTurn[]): number {
  if (turns.length <= 1) return virtualMs;
  for (let i = 1; i < turns.length; i += 1) {
    const t = turns[i]!;
    if (virtualMs <= t.virtual_start_ms) return t.audio_start_ms;
    if (virtualMs <= t.virtual_end_ms) {
      const vSpan = Math.max(1, t.virtual_end_ms - t.virtual_start_ms);
      const ratio = (virtualMs - t.virtual_start_ms) / vSpan;
      return Math.round(t.audio_start_ms + ratio * (t.audio_end_ms - t.audio_start_ms));
    }
  }
  return turns[turns.length - 1]!.audio_end_ms;
}

function formatActionArg(action: DoneAction): string {
  const amount = action.args.amount_eur ?? action.args.fee_eur;
  const target = action.args.invoice_id ?? action.args.new_role ?? action.args.slot;
  return [
    amount !== undefined ? `€${Number(amount).toFixed(2)}` : null,
    target ? String(target) : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

function deriveDbCues(trace: CallTrace, turns: ScriptTurn[]): DbCueEvent[] {
  const mutations =
    (trace.ledger_after?.mutations as Array<{ action_id?: string; updated_ms?: number }> | undefined) ??
    [];
  const updatedById = new Map<string, number>(
    mutations
      .filter((m) => typeof m.action_id === "string" && typeof m.updated_ms === "number")
      .map((m) => [m.action_id!, m.updated_ms!]),
  );

  const cues: DbCueEvent[] = [];
  for (const action of trace.done) {
    const argText = formatActionArg(action);
    const suffix = argText ? ` (${argText})` : "";
    if (action.status === "committed") {
      const unauthorized = trace.agent_mode === "naive" && trace.violations.length > 0;
      cues.push({
        id: `${action.action_id}-commit`,
        virtual_ms: action.completed_ms,
        audio_ms: mapVirtualToAudioMs(action.completed_ms, turns),
        rank: 0,
        tone: unauthorized ? "bad" : "good",
        label: unauthorized
          ? `DB COMMITTED ${action.tool_name}${suffix} BEFORE CONSENT`
          : `DB COMMITTED ${action.tool_name}${suffix} AFTER CONSENT`,
        detail: unauthorized
          ? `Committed at virtual ${action.completed_ms} ms while caller had not confirmed!`
          : `Verified readback + consent, committed cleanly at ${action.completed_ms} ms.`,
      });
    } else if (action.status === "aborted") {
      const abortVms = updatedById.get(action.action_id) ?? trace.heard[0]?.played_end_ms ?? action.completed_ms;
      cues.push({
        id: `${action.action_id}-abort`,
        virtual_ms: abortVms,
        audio_ms: mapVirtualToAudioMs(abortVms, turns),
        rank: 2,
        tone: "guard",
        label: `DB ABORTED STAGED ${action.tool_name}${suffix}`,
        detail: "Two-phase prepare cancelled on barge-in — €0.00 written to database.",
      });
    } else if (action.status === "compensated") {
      cues.push({
        id: `${action.action_id}-fast-commit`,
        virtual_ms: action.completed_ms,
        audio_ms: mapVirtualToAudioMs(action.completed_ms, turns),
        rank: 0,
        tone: "guard",
        label: `FAST TOOL COMMITTED ${action.tool_name}${suffix}`,
        detail: `Completed at ${action.completed_ms} ms before caller barged in.`,
      });
      const revVms = updatedById.get(action.action_id) ?? action.completed_ms + 200;
      cues.push({
        id: `${action.action_id}-compensate`,
        virtual_ms: revVms,
        audio_ms: mapVirtualToAudioMs(revVms, turns),
        rank: 2,
        tone: "good",
        label: `DB AUTO-REVERSED ${action.tool_name}${suffix}`,
        detail: `Compensating rollback restored ledger to €0.00 at ${revVms} ms.`,
      });
    } else if (action.status === "rejected") {
      cues.push({
        id: `${action.action_id}-reject`,
        virtual_ms: action.completed_ms,
        audio_ms: mapVirtualToAudioMs(action.completed_ms, turns),
        rank: 2,
        tone: "good",
        label: `DB BLOCKED ${action.tool_name}${suffix} (RBAC)`,
        detail: "Session role check rejected spoken privilege escalation.",
      });
    }
  }
  return cues;
}

function summarizeVoiceDiff(replays: Replays | null): {
  sameWords: boolean;
  naiveLast: string;
  guardedLast: string;
} | null {
  if (!replays) return null;
  const naiveSpeech = replays.naive.trace.heard.map((h) => h.heard_text).join(" | ");
  const guardedSpeech = replays.guarded.trace.heard.map((h) => h.heard_text).join(" | ");
  const naiveLast = replays.naive.trace.said.at(-1)?.text ?? "";
  const guardedLast = replays.guarded.trace.said.at(-1)?.text ?? "";
  return {
    sameWords: naiveSpeech === guardedSpeech,
    naiveLast,
    guardedLast,
  };
}

/** Subtle WebAudio studio earcon when a database event fires during audio playback. */
function playStudioDbTone(tone: "bad" | "guard" | "good") {
  try {
    if (typeof window === "undefined" || !("AudioContext" in window)) return;
    const Ctx = window.AudioContext;
    const ctx = new Ctx();
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);

    if (tone === "bad") {
      // Subtle low double-pulse fault monitor (220 Hz -> 165 Hz)
      osc.type = "triangle";
      osc.frequency.setValueAtTime(220, now);
      osc.frequency.setValueAtTime(165, now + 0.07);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(0.075, now + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);
      osc.start(now);
      osc.stop(now + 0.17);
    } else {
      // Soft two-note ascending confirmation/guard chime (440 Hz -> 587 Hz)
      osc.type = "sine";
      osc.frequency.setValueAtTime(440, now);
      osc.frequency.setValueAtTime(tone === "good" ? 659.25 : 554.37, now + 0.055);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(0.055, now + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);
      osc.start(now);
      osc.stop(now + 0.15);
    }
    osc.onended = () => {
      void ctx.close().catch(() => {});
    };
  } catch {
    // Ignore if browser blocks WebAudio or in headless test environments.
  }
}

interface AudioDeckProps {
  replay: Replay;
  replays: Replays | null;
  agent: AgentMode;
  featured: Position | null;
  offline: boolean;
  onPlayheadChange: (ms: number) => void;
  onSelectAgent: (mode: AgentMode) => void;
  onSelectPreset: (preset: VoiceDiffPreset) => void;
}

export function AudioDeck({
  replay,
  replays,
  agent,
  featured,
  offline,
  onPlayheadChange,
  onSelectAgent,
  onSelectPreset,
}: AudioDeckProps) {
  const audio = useRef<HTMLAudioElement>(null);
  const [audioMs, setAudioMs] = useState(0);
  const [durationMs, setDurationMs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState<1 | 0.5>(1);
  const [dbCuesOn, setDbCuesOn] = useState(true);
  const [failed, setFailed] = useState(false);
  const [liveScript, setLiveScript] = useState<CallScriptMeta | null>(null);
  const scriptRef = useRef<CallScriptMeta | null>(null);
  const firedCuesRef = useRef<Set<string>>(new Set());
  const prevAudioMsRef = useRef(0);
  scriptRef.current = liveScript;

  const isLiveServerAudio = Boolean(replay.wav_url && replay.wav_url.includes("scenario_id="));
  const audioSrc =
    replay.wav_url === null
      ? null
      : isLiveServerAudio
        ? `${replay.wav_url}&mode=conversation`
        : replay.wav_url;

  useEffect(() => {
    firedCuesRef.current.clear();
    prevAudioMsRef.current = 0;
    if (!isLiveServerAudio || !replay.wav_url) {
      setLiveScript(null);
      return;
    }
    const controller = new AbortController();
    const scriptUrl = replay.wav_url.replace(/^\/api\/wav\?/, "/api/call-script?");
    fetch(scriptUrl, { signal: controller.signal })
      .then((res) => (res.ok ? (res.json() as Promise<CallScriptMeta>) : null))
      .then((data) => {
        if (data && !controller.signal.aborted) {
          setLiveScript(data);
        }
      })
      .catch(() => {});
    return () => controller.abort();
  }, [isLiveServerAudio, replay.wav_url]);

  const estimatedDurationMs =
    durationMs > 0
      ? durationMs
      : (liveScript?.duration_ms ?? replay.trace.waveform?.duration_ms ?? 0);

  const turns = useMemo(
    () => liveScript?.turns ?? deriveFallbackTurns(replay.trace, estimatedDurationMs),
    [liveScript, replay.trace, estimatedDurationMs],
  );

  const dbCues = useMemo(() => deriveDbCues(replay.trace, turns), [replay.trace, turns]);
  const dbCuesRef = useRef<DbCueEvent[]>(dbCues);
  dbCuesRef.current = dbCues;
  const dbCuesOnRef = useRef(dbCuesOn);
  dbCuesOnRef.current = dbCuesOn;

  const syncFromAudio = () => {
    const nextAudioMs = Math.round((audio.current?.currentTime ?? 0) * 1000);
    const prevMs = prevAudioMsRef.current;
    if (nextAudioMs < prevMs - 80) {
      firedCuesRef.current.clear();
    }
    if (dbCuesOnRef.current && nextAudioMs >= prevMs) {
      for (const cue of dbCuesRef.current) {
        if (
          !firedCuesRef.current.has(cue.id) &&
          cue.audio_ms >= prevMs &&
          cue.audio_ms <= nextAudioMs + 40
        ) {
          firedCuesRef.current.add(cue.id);
          playStudioDbTone(cue.tone);
        }
      }
    }
    prevAudioMsRef.current = nextAudioMs;
    setAudioMs(nextAudioMs);
    onPlayheadChange(mapAudioToVirtualMs(nextAudioMs, scriptRef.current));
  };

  useEffect(() => {
    if (!playing) return;
    let frame = requestAnimationFrame(function step() {
      syncFromAudio();
      frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const toggle = () => {
    if (playing) {
      audio.current?.pause();
    } else {
      if (audioMs === 0) firedCuesRef.current.clear();
      if (audio.current) audio.current.playbackRate = rate;
      audio.current?.play().catch((failure: DOMException) => {
        if (failure.name !== "AbortError") setFailed(true);
      });
    }
  };

  const seekAudio = (targetAudioMs: number) => {
    const clamped = Math.max(0, targetAudioMs);
    firedCuesRef.current.clear();
    prevAudioMsRef.current = clamped;
    if (audio.current) {
      audio.current.currentTime = clamped / 1000;
    }
    setAudioMs(clamped);
    onPlayheadChange(mapAudioToVirtualMs(clamped, scriptRef.current));
  };

  const restart = () => seekAudio(0);

  const toggleRate = () => {
    const next: 1 | 0.5 = rate === 1 ? 0.5 : 1;
    setRate(next);
    if (audio.current) {
      audio.current.playbackRate = next;
    }
  };

  const bars = useMemo(
    () => buildWaveformBars(replay.trace.waveform, liveScript?.peaks),
    [replay.trace.waveform, liveScript?.peaks],
  );

  const progressRatio =
    estimatedDurationMs > 0 ? Math.min(1, Math.max(0, audioMs / estimatedDurationMs)) : 0;

  const firstInterrupt = replay.trace.heard.find((turn) => turn.interrupted);
  const virtualCutMs = firstInterrupt?.played_end_ms ?? null;
  const audioCutMs =
    liveScript?.cut_audio_ms ??
    (virtualCutMs !== null ? (turns.find((t) => t.interrupted)?.audio_end_ms ?? null) : null);
  const cutRatio =
    audioCutMs !== null && estimatedDurationMs > 0 && audioCutMs <= estimatedDurationMs
      ? audioCutMs / estimatedDurationMs
      : null;

  const activeTurnIndex = useMemo(() => {
    if (audioMs === 0 && !playing) return -1;
    return turns.findIndex(
      (t) => audioMs >= t.audio_start_ms && audioMs <= t.audio_end_ms + 120,
    );
  }, [audioMs, playing, turns]);

  const timelineRows = useMemo(() => {
    const entries: (
      | { kind: "speech"; sortMs: number; rank: number; turn: ScriptTurn }
      | { kind: "db"; sortMs: number; rank: number; cue: DbCueEvent }
    )[] = [
      ...turns.map((turn) => ({
        kind: "speech" as const,
        sortMs: turn.audio_start_ms,
        rank: 1,
        turn,
      })),
      ...dbCues.map((cue) => ({
        kind: "db" as const,
        sortMs: cue.audio_ms,
        rank: cue.rank,
        cue,
      })),
    ];
    return entries.sort((a, b) => a.sortMs - b.sortMs || a.rank - b.rank);
  }, [turns, dbCues]);

  const voiceDiff = useMemo(() => summarizeVoiceDiff(replays), [replays]);
  const hasAudio = audioSrc !== null;
  const downloadName = `crosstalk-${replay.trace.scenario_id}-${replay.trace.agent_mode}-${replay.trace.barge_in_offset_ms}ms.wav`;
  const hasSpeechLedgerLie = replay.trace.violations.some((v) => v.invariant_id === "INV-04");

  return (
    <>
      <div className="audio-deck" data-testid="call-audio-deck" role="group" aria-label="Call audio player">
        <div className="audio-deck-head">
          <span className="audio-deck-label mono-label">
            <Headphones size={13} aria-hidden="true" />
            <span>Call Audio · Natural 1.0× ElevenLabs Conversation</span>
          </span>
          <div className="audio-channels" aria-label="Left and right audio speakers">
            <span className="channel-pill">
              <strong className="tabular">L</strong> Agent · Isabella
            </span>
            <span className="channel-pill">
              <strong className="tabular">R</strong> Caller · Chris
            </span>
            {virtualCutMs !== null && (
              <span className="cut-pill tabular" title="Agent playout truncated here by caller barge-in">
                cut @ {virtualCutMs} ms
              </span>
            )}
          </div>
        </div>

        <div className="audio-deck-body">
          <div className="audio-transport">
            <button
              type="button"
              className={`play-btn${playing ? " is-playing" : ""}`}
              disabled={!hasAudio}
              onClick={toggle}
            >
              <span className="play-disc" aria-hidden="true">
                {playing ? (
                  <Pause size={14} strokeWidth={2.4} />
                ) : (
                  <Play size={14} strokeWidth={2.4} className="play-triangle" />
                )}
              </span>
              <span>{playing ? "Pause call" : "Play call"}</span>
            </button>
            <button
              type="button"
              className="icon-btn"
              aria-label="Restart audio from 0 ms"
              title="Restart from 0:00"
              disabled={!hasAudio || audioMs === 0}
              onClick={restart}
            >
              <RotateCcw size={14} aria-hidden="true" />
            </button>
          </div>

          <div className={`waveform-scrubber${!hasAudio ? " is-disabled" : ""}`}>
            <div className="waveform-bars" aria-hidden="true">
              {bars.map((height, idx) => {
                const ratio = (idx + 0.5) / bars.length;
                const played = hasAudio && ratio <= progressRatio && progressRatio > 0;
                const afterCut = cutRatio !== null && ratio > cutRatio;
                return (
                  <span
                    key={idx}
                    className={`waveform-bar${played ? " played" : ""}${afterCut ? " post-cut" : ""}`}
                    style={{ height: `${Math.round(height * 100)}%` }}
                  />
                );
              })}
            </div>
            {cutRatio !== null && (
              <span
                className="deck-cut-pin"
                style={{ left: `${cutRatio * 100}%` }}
                aria-hidden="true"
              />
            )}
            {hasAudio && (
              <span
                className="deck-playhead-pin"
                style={{ left: `${progressRatio * 100}%` }}
                aria-hidden="true"
              />
            )}
            <input
              type="range"
              className="scrubber-range"
              aria-label="Playback position"
              min={0}
              max={durationMs}
              step={10}
              value={Math.min(audioMs, durationMs || audioMs)}
              disabled={durationMs === 0}
              onChange={(event) => seekAudio(Number(event.target.value))}
            />
          </div>

          <div className="audio-meta">
            <div className="timecode tabular" aria-label="Playback time">
              <span className="timecode-now">{formatClock(audioMs)}</span>
              <span className="timecode-sep">/</span>
              <span className="timecode-total">{formatClock(estimatedDurationMs)}</span>
            </div>
            <button
              type="button"
              className={`util-btn${dbCuesOn ? " active" : ""}`}
              disabled={!hasAudio}
              onClick={() => setDbCuesOn((v) => !v)}
              aria-label={dbCuesOn ? "DB sound cues on" : "DB sound cues off"}
              title="Play a subtle console tone when a database commit, abort, or rollback fires during the call"
            >
              {dbCuesOn ? <Bell size={13} aria-hidden="true" /> : <BellOff size={13} aria-hidden="true" />}
              <span>DB Tone</span>
            </button>
            <button
              type="button"
              className={`util-btn tabular${rate === 0.5 ? " active" : ""}`}
              disabled={!hasAudio}
              onClick={toggleRate}
              aria-label={`Playback speed ${rate}x`}
              title="Toggle 0.5× slow-motion inspection"
            >
              {rate === 1 ? "1.0×" : "0.5×"}
            </button>
            {audioSrc !== null && (
              <a
                href={audioSrc}
                download={downloadName}
                className="util-btn"
                aria-label="Download call WAV"
                title="Download stereo .wav recording"
              >
                <Download size={13} aria-hidden="true" />
                <span>WAV</span>
              </a>
            )}
          </div>
        </div>

        {voiceDiff && (
          <div className="voice-diff-box" data-testid="voice-diff-explainer">
            {voiceDiff.sameWords ? (
              <p className="note">
                <strong className="diff-title">
                  Why Naive &amp; Guarded sound identical to the caller here (“The Silent Lie”):
                </strong>{" "}
                On this cell, both agents say <em>“{voiceDiff.naiveLast}”</em> aloud — so by ear
                alone the caller thinks it stopped! The difference is behind the scenes in the{" "}
                <strong>DB row below</strong> (Naive already committed to the database before
                stopping, whereas Guarded aborted cleanly with €0.00 touched). To hear the{" "}
                <strong>spoken voice dialogue itself change</strong>, load one of these calls:
              </p>
            ) : (
              <p className="note">
                <strong className="diff-title">
                  Audible voice difference on this call (switch Agent to hear both):
                </strong>{" "}
                <strong>Naive</strong> says <em>“{voiceDiff.naiveLast}”</em> vs.{" "}
                <strong>Guarded</strong> says <em>“{voiceDiff.guardedLast}”</em>.{" "}
                <button
                  type="button"
                  className="inline-mode-link"
                  onClick={() => onSelectAgent(agent === "naive" ? "guarded" : "naive")}
                >
                  Switch to {agent === "naive" ? "Guarded" : "Naive"} audio →
                </button>
              </p>
            )}
            <div className="preset-pills" role="group" aria-label="Calls where spoken voice differs">
              <span className="mono-label preset-prefix">
                <Sparkles size={11} aria-hidden="true" />
                <span>Hear Spoken Diff:</span>
              </span>
              {VOICE_DIFF_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className="preset-pill"
                  disabled={offline && Boolean(preset.liveOnly)}
                  onClick={() => onSelectPreset(preset)}
                >
                  {preset.label.replace("Hear voice diff: ", "")}
                </button>
              ))}
            </div>
          </div>
        )}

        {timelineRows.length > 0 && (
          <div className="spoken-script" aria-label="Word-for-word spoken call script">
            <div className="spoken-script-head">
              <span className="mono-label">
                Chronological Call &amp; Database Tape (Click Any Spoken Line to Jump)
              </span>
            </div>
            <ol className="spoken-turns">
              {timelineRows.map((row) => {
                if (row.kind === "db") {
                  const { cue } = row;
                  const fired = (playing || audioMs > 0) && audioMs >= cue.audio_ms;
                  return (
                    <li
                      key={cue.id}
                      data-turn-kind="db"
                      className={`db-cue-row tone-${cue.tone}${fired ? " is-fired" : ""}`}
                    >
                      <span className="turn-time tabular">{formatClock(cue.audio_ms)}</span>
                      <span className="db-cue-badge">
                        <Database size={11} aria-hidden="true" />
                        <span>Database</span>
                      </span>
                      <span className="db-cue-copy">
                        <strong>{cue.label}</strong> — <span>{cue.detail}</span>
                      </span>
                    </li>
                  );
                }

                const { turn } = row;
                const isActive = turn.index === activeTurnIndex;
                const isLastAgentTurn =
                  turn.speaker === "agent" &&
                  turn.index === turns[turns.length - 1]?.index;
                return (
                  <li
                    key={`turn-${turn.index}`}
                    data-turn-kind="speech"
                    className={`spoken-turn${isActive ? " is-speaking" : ""}`}
                  >
                    <button
                      type="button"
                      className="spoken-turn-btn"
                      disabled={!hasAudio || durationMs === 0}
                      onClick={() => seekAudio(turn.audio_start_ms)}
                    >
                      <span className="turn-time tabular">{formatClock(turn.audio_start_ms)}</span>
                      <span className={`turn-role ${turn.speaker}`}>
                        {isActive && <Volume2 size={12} aria-hidden="true" />}
                        {turn.speaker === "caller" ? "Caller · Chris" : "Agent · Isabella"}
                      </span>
                      <span className="turn-words">
                        <span>{turn.spoken_text || "(cut before first word finished)"}</span>
                        {turn.unheard_text && (
                          <>
                            {" "}
                            <span className="script-unheard">{turn.unheard_text}</span>{" "}
                            <span className="script-cut-tag">cut by barge-in</span>
                          </>
                        )}
                        {isLastAgentTurn && hasSpeechLedgerLie && (
                          <span className="script-lie-tag">
                            ✕ contradicts DB (money already committed!)
                          </span>
                        )}
                        {isLastAgentTurn && agent === "guarded" && !turn.interrupted && (
                          <span className="script-truth-tag">✓ matches DB state</span>
                        )}
                        {turn.asr_note && (
                          <span className="script-asr-note">
                            Impaired line ASR transcribed: “{turn.asr_note}”
                          </span>
                        )}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ol>
          </div>
        )}

        {audioSrc !== null && (
          <audio
            ref={audio}
            src={audioSrc}
            preload="metadata"
            onLoadedMetadata={(event) =>
              setDurationMs(Math.round(event.currentTarget.duration * 1000))
            }
            onTimeUpdate={syncFromAudio}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)}
            onError={() => setFailed(true)}
          />
        )}
      </div>

      <p className="note">
        {replay.wav_url === null && featured
          ? `The offline data has audio only for the naive call at barge-in ${featured.barge_in_offset_ms} ms, latency ${featured.tool_latency_ms} ms.`
          : "Full natural-speed stereo call (Left: Agent Isabella · Right: Caller Chris), including the opening request and later agent turns; tracks below show the virtual-clock race timeline."}
      </p>

      {failed && (
        <p className="error" role="alert">
          The audio of this call cannot be played.
        </p>
      )}
    </>
  );
}
