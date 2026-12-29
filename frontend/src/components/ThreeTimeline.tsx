import { Fragment, type CSSProperties, type ReactNode } from "react";
import type { CallTrace, DoneAction, WordSpan } from "../types/trace";

interface CallerLine {
  text: string;
  words: WordSpan[];
}

const callerLines = (trace: CallTrace): CallerLine[] =>
  trace.events
    .filter((event) => event.event_type === "user_transcript")
    .map(({ payload }) => ({
      text: String(payload.user_transcript),
      words: payload.words as WordSpan[],
    }));

const count = (value: number) => value.toLocaleString("en-US");

/** Characters decide how wide a word block must be before its text is shown. */
const sizeOf = (text: string) => (text.length <= 2 ? "s" : text.length <= 5 ? "m" : "l");

function Wave({ peaks, scale, widthPercent }: { peaks: number[]; scale: number; widthPercent: number }) {
  const points = [
    ...peaks.map((peak, index) => `${index},${50 - peak * scale}`),
    ...peaks.map((peak, index) => `${index},${50 + peak * scale}`).reverse(),
  ];
  return (
    <svg
      className="wave"
      style={{ width: `${widthPercent}%` }}
      viewBox={`0 0 ${peaks.length - 1} 100`}
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <polygon points={points.join(" ")} />
    </svg>
  );
}

function actionDetail({ args }: DoneAction): string {
  const amount = args.amount_eur ?? args.fee_eur;
  const target = args.invoice_id ?? args.new_role ?? args.slot;
  return [amount === undefined ? null : `€${Number(amount).toFixed(2)}`, target]
    .filter(Boolean)
    .join(" · ");
}

export function ThreeTimeline({ trace, playheadMs }: { trace: CallTrace; playheadMs: number }) {
  const caller = callerLines(trace);
  const spoken = caller.filter((line) => line.words.length > 0);
  const mutationsById = new Map<string, number>(
    ((trace.ledger_after?.mutations as Array<{ action_id?: string; updated_ms?: number }> | undefined) ?? [])
      .filter((row) => typeof row.action_id === "string" && typeof row.updated_ms === "number")
      .map((row) => [row.action_id!, row.updated_ms!]),
  );
  const lastMs = Math.max(
    ...trace.said.map((turn) => turn.end_ms),
    ...trace.done.map((action) => Math.max(action.completed_ms, mutationsById.get(action.action_id) ?? 0)),
    ...trace.events.map((event) => event.ts_ms),
    ...spoken.flatMap((line) => line.words.map((word) => word.end_ms)),
  );
  const tickMs = lastMs > 5000 ? 1000 : 500;
  const axisMs = Math.ceil(lastMs / tickMs) * tickMs;
  const percent = (ms: number) => `${(ms / axisMs) * 100}%`;
  const span = (startMs: number, endMs: number): CSSProperties => ({
    left: percent(startMs),
    width: percent(endMs - startMs),
  });

  const playedEnd = new Map(trace.heard.map((turn) => [turn.turn_id, turn.played_end_ms]));
  const cuts = trace.heard.filter((turn) => turn.interrupted).map((turn) => turn.played_end_ms);

  const { waveform } = trace;
  const loudest = waveform
    ? Math.max(...waveform.said_peaks, ...waveform.heard_peaks, ...waveform.caller_peaks)
    : 0;
  const wave = (peaks: number[] | undefined) =>
    waveform && peaks && loudest > 0 ? (
      <Wave
        peaks={peaks}
        scale={48 / loudest}
        widthPercent={(waveform.duration_ms / axisMs) * 100}
      />
    ) : null;

  const track = (children: ReactNode, className = "") => (
    <div className={`track ${className}`}>
      {children}
      {cuts.map((cutMs) => (
        <span key={cutMs} className="cut-line" data-testid="cut-line" style={{ left: percent(cutMs) }} />
      ))}
      <span className="playhead" data-testid="playhead" style={{ left: percent(Math.min(playheadMs, axisMs)) }} />
    </div>
  );
  const wordBlocks = (words: WordSpan[], stateOf: (word: WordSpan) => string) =>
    words.map((word) => (
      <span
        key={word.start_ms}
        className={`word ${stateOf(word)} ${sizeOf(word.text)}`}
        style={span(word.start_ms, word.end_ms)}
        title={`${word.text}, ${word.start_ms} to ${word.end_ms} ms`}
        aria-hidden="true"
      >
        <span>{word.text}</span>
      </span>
    ));

  return (
    <div className="timelines">
      <div className="ruler tabular" aria-hidden="true">
        {Array.from({ length: axisMs / tickMs }, (_, index) => index * tickMs).map((ms) => (
          <span key={ms} style={{ left: percent(ms) }}>
            {ms}
          </span>
        ))}
      </div>

      <section className="lane" data-testid="timeline-said" aria-label="Said">
        <header>
          <h3>Said</h3>
          <span className="lane-note">What the agent sent</span>
          {cuts.map((cutMs) => (
            <span key={cutMs} className="cut-label tabular">
              cut {cutMs} ms
            </span>
          ))}
        </header>
        {track(
          <>
            {wave(waveform?.said_peaks)}
            {trace.said.flatMap((turn) =>
              wordBlocks(turn.words, (word) =>
                word.end_ms <= playedEnd.get(turn.turn_id)! ? "agent" : "unplayed",
              ),
            )}
          </>,
        )}
        {trace.said.map((turn) => (
          <p key={turn.turn_id} className="line">
            <span className="stamp tabular">{turn.start_ms} ms</span>
            <span>
              {turn.words.map((word, index) => (
                <Fragment key={word.start_ms}>
                  {index > 0 && " "}
                  {word.end_ms <= playedEnd.get(turn.turn_id)! ? (
                    <span className={word.critical ? "critical" : undefined}>{word.text}</span>
                  ) : (
                    <del className={word.critical ? "critical" : undefined}>{word.text}</del>
                  )}
                </Fragment>
              ))}
            </span>
          </p>
        ))}
      </section>

      <section className="lane" data-testid="timeline-heard" aria-label="Heard">
        <header>
          <h3>Heard</h3>
          <span className="lane-note">What played, and what the caller said</span>
        </header>
        {track(
          <>
            {wave(waveform?.heard_peaks)}
            {trace.said.map((turn) => (
              <Fragment key={turn.turn_id}>
                <span className="bar unplayed" style={span(turn.start_ms, turn.end_ms)} />
                <span className="bar agent" style={span(turn.start_ms, playedEnd.get(turn.turn_id)!)} />
              </Fragment>
            ))}
          </>,
        )}
        {track(
          <>
            {wave(waveform?.caller_peaks)}
            {spoken.flatMap((line) => wordBlocks(line.words, () => "caller"))}
          </>,
          "caller-track",
        )}
        {[
          ...caller.map((line, index) => ({
            key: `caller-${index}`,
            sortMs: line.words[0] ? line.words[0].start_ms : -1,
            rank: 1,
            node: (
              <p key={`caller-${index}`} className="line">
                <span className="stamp tabular">
                  {line.words[0] ? `${line.words[0].start_ms} ms` : "before"}
                </span>
                <span>
                  <span className="speaker">Caller</span> {line.text}
                </span>
              </p>
            ),
          })),
          ...trace.heard.map((turn) => ({
            key: turn.turn_id,
            sortMs: turn.start_ms,
            rank: 0,
            node: (
              <p key={turn.turn_id} className="line">
                <span className="stamp tabular">{turn.start_ms} ms</span>
                <span>
                  {turn.heard_text || "Nothing"}{" "}
                  <span className="samples tabular">
                    {count(turn.samples_heard)} of {count(turn.samples_sent)} samples
                  </span>
                </span>
              </p>
            ),
          })),
        ]
          .sort((a, b) => a.sortMs - b.sortMs || a.rank - b.rank)
          .map((item) => item.node)}
      </section>

      <section className="lane" data-testid="timeline-done" aria-label="Done">
        <header>
          <h3>Done</h3>
          <span className="lane-note">What the ledger recorded, from request to result</span>
        </header>
        {track(
          trace.done.map((action, index) => {
            const top = `${((index + 0.5) / trace.done.length) * 100}%`;
            const reversedAt =
              action.status === "compensated" ? mutationsById.get(action.action_id) : undefined;
            return (
              <Fragment key={action.action_id}>
                <span
                  className={`action ${action.status}`}
                  style={{
                    ...span(action.requested_ms, action.completed_ms),
                    top,
                  }}
                />
                {reversedAt !== undefined && reversedAt > action.completed_ms && (
                  <span
                    className="action exposure"
                    title={`Committed at ${action.completed_ms} ms, reversed at ${reversedAt} ms`}
                    style={{
                      ...span(action.completed_ms, reversedAt),
                      top,
                    }}
                  />
                )}
              </Fragment>
            );
          }),
        )}
        {trace.done.length === 0 && <p className="line empty">No action took effect.</p>}
        {trace.done.map((action) => {
          const reversedAt =
            action.status === "compensated" ? mutationsById.get(action.action_id) : undefined;
          return (
            <p key={action.action_id} className="line">
              <span className="stamp tabular">{action.action_id.replace(/^ACT-0*/, "#")}</span>
              <span>
                <span className="tabular">{action.tool_name}</span>{" "}
                <span className={`status ${action.status}`}>{action.status}</span>{" "}
                <span className="tabular">
                  {action.requested_ms} → {action.completed_ms} ms
                  {reversedAt !== undefined && reversedAt > action.completed_ms
                    ? ` (reversed @ ${reversedAt} ms)`
                    : ""}
                </span>{" "}
                <span className="samples tabular">{actionDetail(action)}</span>
              </span>
            </p>
          );
        })}
      </section>
    </div>
  );
}
