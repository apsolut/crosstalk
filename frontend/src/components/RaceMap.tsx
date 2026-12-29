import { useRef, type KeyboardEvent } from "react";
import type { Outcome, Position, Sweep, SweepCell } from "../api";

const OUTCOMES: Record<Outcome, { symbol: string; label: string }> = {
  violation: { symbol: "✕", label: "violation" },
  guarded_aborted: { symbol: "⊘", label: "aborted" },
  compensated: { symbol: "↺", label: "compensated" },
  clean: { symbol: "✓", label: "clean" },
};

interface Props {
  sweep: Sweep;
  position: Position;
  isAvailable: (cell: SweepCell) => boolean;
  onSelect: (cell: SweepCell) => void;
}

export function RaceMap({ sweep, position, isAvailable, onSelect }: Props) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const columns = sweep.tool_latencies_ms.length;
  const selected = sweep.cells.findIndex(
    (cell) =>
      cell.barge_in_offset_ms === position.barge_in_offset_ms &&
      cell.tool_latency_ms === position.tool_latency_ms &&
      cell.seed === position.seed,
  );

  const onKeyDown = (event: KeyboardEvent, index: number) => {
    const column = index % columns;
    const target = {
      ArrowLeft: column > 0 ? index - 1 : index,
      ArrowRight: column < columns - 1 ? index + 1 : index,
      ArrowUp: index - columns,
      ArrowDown: index + columns,
    }[event.key];
    if (target === undefined) return;
    event.preventDefault();
    buttons.current[target]?.focus();
  };

  return (
    <div className="race-map">
      <div className="axis-title" aria-hidden="true">
        <span>Barge-in ↓</span>
        <span>Tool latency, ms →</span>
      </div>
      <div className="race-grid" data-testid="race-map-grid" role="group" aria-label="Race Map">
        <span />
        {sweep.tool_latencies_ms.map((latency) => (
          <span key={latency} className="grid-label column tabular" aria-hidden="true">
            {latency}
          </span>
        ))}
        {sweep.cells.map((cell, index) => {
          const { symbol, label } = OUTCOMES[cell.outcome];
          const button = (
            <button
              key={cell.seed}
              ref={(element) => {
                buttons.current[index] = element;
              }}
              type="button"
              className={`cell ${cell.outcome}`}
              aria-label={`Barge-in ${cell.barge_in_offset_ms} ms, tool latency ${cell.tool_latency_ms} ms: ${label}`}
              aria-pressed={index === selected}
              tabIndex={index === Math.max(selected, 0) ? 0 : -1}
              disabled={!isAvailable(cell)}
              title={cell.violation_ids.join(", ") || undefined}
              onClick={() => onSelect(cell)}
              onKeyDown={(event) => onKeyDown(event, index)}
            >
              {symbol}
            </button>
          );
          if (index % columns > 0) return button;
          return [
            <span
              key={`row-${cell.barge_in_offset_ms}`}
              className="grid-label row tabular"
              aria-hidden="true"
            >
              {cell.barge_in_offset_ms}
            </span>,
            button,
          ];
        })}
      </div>
      <p className="legend note" aria-hidden="true">
        {[...new Set(sweep.cells.map((cell) => cell.outcome))].map((outcome) => (
          <span key={outcome}>
            {OUTCOMES[outcome].symbol} {OUTCOMES[outcome].label}
          </span>
        ))}
      </p>
    </div>
  );
}
