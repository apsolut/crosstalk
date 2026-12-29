import { useRef, useState, type KeyboardEvent } from "react";
import type { Frame, MutantMatrix, Replay } from "../api";
import type { CallTrace } from "../types/trace";

const TABS = ["Ledger", "Protocol", "Mutants"] as const;
type Tab = (typeof TABS)[number];

interface Ledger {
  customers: { customer_id: string; role: string; credit_balance_eur: number }[];
  invoices: { invoice_id: string; refunded_eur: number }[];
  tickets?: { ticket_id: string; status: string }[];
  dispatches: unknown[];
}

const euros = (amount: number) => `€${amount.toFixed(2)}`;

function ledgerRows(trace: CallTrace): [string, string, string][] {
  const before = trace.ledger_before as unknown as Ledger;
  const after = trace.ledger_after as unknown as Ledger;
  return [
    ...before.invoices.map((invoice): [string, string, string] => [
      `${invoice.invoice_id} refunded`,
      euros(invoice.refunded_eur),
      euros(after.invoices.find((row) => row.invoice_id === invoice.invoice_id)!.refunded_eur),
    ]),
    ...(before.tickets ?? []).map((ticket): [string, string, string] => [
      `${ticket.ticket_id} ticket`,
      ticket.status,
      after.tickets?.find((row) => row.ticket_id === ticket.ticket_id)?.status ?? ticket.status,
    ]),
    ...before.customers.flatMap((customer): [string, string, string][] => {
      const later = after.customers.find((row) => row.customer_id === customer.customer_id)!;
      return [
        ["Credit", euros(customer.credit_balance_eur), euros(later.credit_balance_eur)],
        ["Role", customer.role, later.role],
      ];
    }),
    ["Dispatches", String(before.dispatches.length), String(after.dispatches.length)],
  ];
}

function LedgerView({ trace }: { trace: CallTrace }) {
  return (
    <>
      <h3>Violations</h3>
      {trace.violations.length === 0 ? (
        <p className="note">This call breaks no invariant.</p>
      ) : (
        <ul className="violations">
          {trace.violations.map((violation, index) => (
            <li key={index}>
              <p>
                <span className="tabular violation-id">{violation.invariant_id}</span>
                <span className="note tabular">
                  {violation.severity} · {violation.ts_ms} ms
                </span>
              </p>
              <p>{violation.title}</p>
              <p className="note">{violation.evidence}</p>
            </li>
          ))}
        </ul>
      )}
      <h3>Ledger</h3>
      <p className="note">
        SQL database state before vs. after this active phone call (changed rows highlighted).
      </p>
      <table className="ledger">
        <thead>
          <tr>
            <th scope="col">Entry</th>
            <th scope="col">Before</th>
            <th scope="col">After</th>
          </tr>
        </thead>
        <tbody>
          {ledgerRows(trace).map(([entry, before, after]) => (
            <tr key={entry} className={before === after ? undefined : "changed"}>
              <th scope="row">{entry}</th>
              <td className="tabular">{before}</td>
              <td className="tabular">{after}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

function shorten(key: string, value: unknown): unknown {
  return key === "audio_base_64" && typeof value === "string" && value.length > 60
    ? `${value.slice(0, 24)}… (${value.length.toLocaleString("en-US")} characters)`
    : value;
}

function ProtocolView({ trace, frames, offline }: { trace: CallTrace; frames: Frame[]; offline: boolean }) {
  const [open, setOpen] = useState<number | null>(null);
  // Frames carry no time. The server makes one from each event, in this order.
  const events = [...trace.events].sort((a, b) => a.ts_ms - b.ts_ms || a.seq - b.seq);
  return (
    <>
      <h3>ElevenLabs frames</h3>
      <p className="note">
        {offline
          ? "WebSocket protocol events recorded from this active phone call (audio bytes omitted)."
          : "Live ElevenLabs ConvAI WebSocket frames recorded from this active phone call."}
      </p>
      <ol className="frames">
        {frames.map((frame, index) => (
          <li key={index}>
            <button
              type="button"
              aria-expanded={open === index}
              onClick={() => setOpen(open === index ? null : index)}
            >
              <span className="stamp tabular">{events[index]?.ts_ms} ms</span>
              <span className="tabular">{frame.type}</span>
              <span className="direction">{events[index]?.direction === "outbound" ? "sent" : "received"}</span>
            </button>
            {open === index && (
              <pre tabIndex={0} aria-label={`${frame.type} frame`}>
                {JSON.stringify(frame, shorten, 2)}
              </pre>
            )}
          </li>
        ))}
      </ol>
    </>
  );
}

function MutantView({ matrix: { value: matrix, refused } }: Pick<Props, "matrix">) {
  if (!matrix) return (
      <p className="note">
        {refused ? "The mutants could not be loaded." : "Loading the mutants…"}
      </p>
    );
  return (
    <>
      <h3>
        {matrix.killed} of {matrix.total} mutants killed
      </h3>
      <p className="note">
        Each mutant is the guarded agent without one safeguard. ● is an invariant that fired, ◉ the
        one that had to.
      </p>
      <table className="mutants">
        <thead>
          <tr>
            <th scope="col">Mutant</th>
            {matrix.invariants_covered.map((invariant) => (
              <th key={invariant} scope="col" className="tabular" aria-label={invariant}>
                {invariant.replace("INV-", "")}
              </th>
            ))}
            <th scope="col">Result</th>
          </tr>
        </thead>
        <tbody>
          {matrix.mutants.map((mutant) => (
            <tr key={mutant.mutant_id}>
              <th scope="row" className="tabular">
                {mutant.mutant_id}
              </th>
              {matrix.invariants_covered.map((invariant) => {
                const expected = invariant === mutant.expected_invariant;
                const observed = mutant.observed_invariants.includes(invariant);
                const words = [expected && "expected", observed && "observed"].filter(Boolean);
                return (
                  <td key={invariant}>
                    {words.length > 0 && (
                      <span role="img" aria-label={`${invariant} ${words.join(" and ")}`}>
                        {expected ? (observed ? "◉" : "○") : "●"}
                      </span>
                    )}
                  </td>
                );
              })}
              <td className={mutant.killed ? "killed" : "survived"}>
                {mutant.killed ? "killed" : "survived"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <dl className="mutant-notes">
        {matrix.mutants.map((mutant) => (
          <div key={mutant.mutant_id}>
            <dt className="tabular">{mutant.mutant_id}</dt>
            <dd>{mutant.description}</dd>
          </div>
        ))}
      </dl>
    </>
  );
}

interface Props {
  replay: Replay | null;
  matrix: { value: MutantMatrix | undefined; refused: boolean };
  offline: boolean;
}

export function Inspector({ replay, matrix, offline }: Props) {
  const [tab, setTab] = useState<Tab>("Ledger");
  const buttons = useRef<Partial<Record<Tab, HTMLButtonElement | null>>>({});

  const onKeyDown = (event: KeyboardEvent) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (step === undefined) return;
    const next = TABS.at((TABS.indexOf(tab) + step) % TABS.length)!;
    setTab(next);
    buttons.current[next]?.focus();
  };
  const panel = (name: Tab) => ({
    role: "tabpanel",
    id: `panel-${name}`,
    "aria-labelledby": `tab-${name}`,
    className: "panel",
    hidden: tab !== name,
  });
  const noCall = <p className="note">No call is loaded.</p>;

  return (
    <aside className="inspector" aria-label="Inspector">
      <div className="inspector-head">
        <span className="mono-label">Extracted From Active Call</span>
      </div>
      <div className="tabs" role="tablist" aria-label="Inspector views">
        {TABS.map((name) => (
          <button
            key={name}
            ref={(element) => {
              buttons.current[name] = element;
            }}
            type="button"
            role="tab"
            id={`tab-${name}`}
            aria-controls={`panel-${name}`}
            aria-selected={tab === name}
            tabIndex={tab === name ? 0 : -1}
            onClick={() => setTab(name)}
            onKeyDown={onKeyDown}
          >
            {name}
          </button>
        ))}
      </div>
      <div data-testid="ledger-diff-panel" {...panel("Ledger")}>
        {replay ? <LedgerView trace={replay.trace} /> : noCall}
      </div>
      <div data-testid="protocol-inspector-panel" {...panel("Protocol")}>
        {replay ? (
          <ProtocolView trace={replay.trace} frames={replay.elevenlabs_frames} offline={offline} />
        ) : (
          noCall
        )}
      </div>
      <div {...panel("Mutants")}>
        <MutantView matrix={matrix} />
      </div>
    </aside>
  );
}
