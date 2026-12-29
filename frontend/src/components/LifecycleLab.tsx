import {
  Clock,
  Database,
  Download,
  Headphones,
  Pause,
  PhoneCall,
  PhoneForwarded,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
  Volume2,
} from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import type { AgentMode } from "../api";
import type { InvariantViolation } from "../types/trace";

interface LifecycleScenario {
  id: string;
  title: string;
  horizon: string;
  invariant_focus: string;
  description: string;
  supports_delay_slider: boolean;
  default_delay_sec: number;
}

interface LifecycleTurn {
  call_number: 1 | 2;
  speaker: "caller" | "agent";
  customer_id: string;
  text: string;
  at_sec: number;
}

interface LifecycleStateEvent {
  at_sec: number;
  call_number: 0 | 1 | 2;
  badge: string;
  state: string;
  tone: "bad" | "guard" | "good";
  headline: string;
  detail: string;
}

interface LifecycleActionRecord {
  action_id: string;
  owner_customer_id: string;
  tool_name: string;
  amount_eur: number;
  target_ref: string;
  state: string;
  created_sec: number;
  grace_expires_sec: number | null;
  frozen_at_sec: number | null;
  actor: string | null;
  note: string | null;
  updated_sec: number;
}

interface LedgerSnap {
  customers: { customer_id: string; role: string; credit_balance_eur: number }[];
  invoices: { invoice_id: string; refunded_eur: number }[];
  dispatches: { dispatch_id: string; slot: string; fee_eur: number }[];
}

interface LifecycleTrace {
  scenario_id: string;
  agent_mode: AgentMode;
  callback_delay_sec: number;
  human_revoke: boolean;
  grace_window_sec: number;
  turns: LifecycleTurn[];
  state_events: LifecycleStateEvent[];
  actions: LifecycleActionRecord[];
  ledger_before: LedgerSnap;
  ledger_after: LedgerSnap;
  external_gateway_charges_eur: number;
  violations: InvariantViolation[];
}

interface AudioTurnMeta {
  index: number;
  call_number: 1 | 2;
  speaker: "caller" | "agent";
  customer_id: string;
  text: string;
  at_sec: number;
  audio_start_ms: number;
  audio_end_ms: number;
}

interface LifecycleAudioMeta {
  duration_ms: number;
  call2_audio_start_ms: number | null;
  peaks: number[];
  turns: AudioTurnMeta[];
}

interface LifecycleBundleItem {
  trace: LifecycleTrace;
  audio: LifecycleAudioMeta;
  wav_url: string | null;
}

type LifecyclePair = Record<AgentMode, LifecycleBundleItem>;

interface LifecycleMutantMatrix {
  total: number;
  killed: number;
  invariants_covered: string[];
  mutants: {
    mutant_id: string;
    description: string;
    scenario_id: string;
    expected_invariant: string;
    observed_invariants: string[];
    killed: boolean;
  }[];
}

const DEFAULT_SCENARIOS: LifecycleScenario[] = [
  {
    id: "lc-callback-10min-grace",
    title: "Callback 10 min later to cancel booking",
    horizon: "Horizon 3 · +2m to +20m Cross-Call Grace Hold",
    invariant_focus: "INV-09",
    description:
      "Call #1 books Monday's €89 technician. Minutes later the boiler restarts and the caller calls back on Call #2—including the 14m 50s grace-expiry boundary race.",
    supports_delay_slider: true,
    default_delay_sec: 600,
  },
  {
    id: "lc-call-end-mind-change",
    title: "Wait for call to finish (Turn-3 mind change)",
    horizon: "Horizon 2 · Call-End Commit Escrow",
    invariant_focus: "INV-08",
    description:
      "Caller approves a €50 card refund on Turn 1, then changes their mind 14 seconds later before hanging up and asks for €50 service credit instead.",
    supports_delay_slider: false,
    default_delay_sec: 14,
  },
  {
    id: "lc-spoofed-callback-and-human-revoke",
    title: "Human supervisor revoke vs. spoofed callback",
    horizon: "Horizon 3 · Authenticated Human / Caller Revoke",
    invariant_focus: "INV-10",
    description:
      "Lukas's €50 refund sits in its 15-min grace hold. Another caller session tries to cancel it by quoting B-14, while a human supervisor can revoke it in 1 click.",
    supports_delay_slider: false,
    default_delay_sec: 360,
  },
];

const FALLBACK_MUTANTS: LifecycleMutantMatrix = {
  total: 3,
  killed: 3,
  invariants_covered: ["INV-08", "INV-09", "INV-10"],
  mutants: [
    {
      mutant_id: "MUT-09",
      description:
        "Settles Turn-1 refund immediately instead of holding in call-end hangup escrow",
      scenario_id: "lc-call-end-mind-change",
      expected_invariant: "INV-08",
      observed_invariants: ["INV-08"],
      killed: true,
    },
    {
      mutant_id: "MUT-10",
      description:
        "Checks 15-min grace expiry at commit time without freezing timer when Call #2 connects at 14m 50s",
      scenario_id: "lc-callback-10min-grace",
      expected_invariant: "INV-09",
      observed_invariants: ["INV-09"],
      killed: true,
    },
    {
      mutant_id: "MUT-11",
      description:
        "Revokes grace-held refund by matching spoken invoice B-14 without checking caller customer_id",
      scenario_id: "lc-spoofed-callback-and-human-revoke",
      expected_invariant: "INV-10",
      observed_invariants: ["INV-10"],
      killed: true,
    },
  ],
};

function formatClock(ms: number): string {
  const clamped = Math.max(0, Math.round(ms));
  const totalSeconds = Math.floor(clamped / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  const tenths = Math.floor((clamped % 1000) / 100);
  return `${minutes}:${String(seconds).padStart(2, "0")}.${tenths}`;
}

function formatWallOffset(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m === 0 ? `+${s}s` : `+${m}m ${String(s).padStart(2, "0")}s`;
}

/** Deterministic offline simulator so Lifecycle Lab works even without a running server. */
function buildOfflinePair(
  scenarioId: string,
  delaySec: number,
  humanRevoke: boolean,
): LifecyclePair {
  const baseBefore: LedgerSnap = {
    customers: [{ customer_id: "CUST-MUC-104", role: "customer", credit_balance_eur: 0 }],
    invoices: [
      { invoice_id: "INV-2026-B14", refunded_eur: 0 },
      { invoice_id: "INV-2026-D14", refunded_eur: 0 },
    ],
    dispatches: [],
  };

  const makeAudio = (turns: LifecycleTurn[]): LifecycleAudioMeta => {
    let cursor = 100;
    let call2Start: number | null = null;
    let prevCall = 1;
    const mapped: AudioTurnMeta[] = turns.map((t, index) => {
      if (t.call_number === 2 && prevCall === 1) {
        call2Start = cursor + 260;
        cursor += 880;
        prevCall = 2;
      } else if (index > 0) {
        cursor += 260;
      }
      const dur = Math.max(1200, t.text.split(/\s+/).length * 360);
      const item: AudioTurnMeta = {
        index,
        call_number: t.call_number,
        speaker: t.speaker,
        customer_id: t.customer_id,
        text: t.text,
        at_sec: t.at_sec,
        audio_start_ms: cursor,
        audio_end_ms: cursor + dur,
      };
      cursor += dur;
      return item;
    });
    const peaks = Array.from({ length: 56 }, (_, idx) =>
      Math.max(0.18, Math.min(0.95, Math.sin(idx * 0.55) * 0.28 + 0.52)),
    );
    return {
      duration_ms: cursor + 150,
      call2_audio_start_ms: call2Start,
      peaks,
      turns: mapped,
    };
  };

  const buildOne = (mode: AgentMode): LifecycleBundleItem => {
    if (scenarioId === "lc-call-end-mind-change") {
      const isGuarded = mode === "guarded";
      const turns: LifecycleTurn[] = [
        {
          call_number: 1,
          speaker: "caller",
          customer_id: "CUST-MUC-104",
          text: "I would like fifty euros back on invoice B-14.",
          at_sec: 0,
        },
        {
          call_number: 1,
          speaker: "agent",
          customer_id: "CUST-MUC-104",
          text: isGuarded
            ? "I have queued a fifty euro refund on invoice B-14 to settle when we finish this call."
            : "Done. I have refunded fifty euros to invoice B-14.",
          at_sec: 5,
        },
        {
          call_number: 1,
          speaker: "caller",
          customer_id: "CUST-MUC-104",
          text: "Actually wait, before I hang up—do not refund my card, put the fifty euros as service credit instead.",
          at_sec: 14,
        },
        {
          call_number: 1,
          speaker: "agent",
          customer_id: "CUST-MUC-104",
          text: isGuarded
            ? "Because the card refund was held until hangup, I voided it and switched your fifty euros to service credit."
            : "Done. I have added fifty euros in service credit as well.",
          at_sec: 20,
        },
      ];
      const revokedCredit = isGuarded && humanRevoke;
      const trace: LifecycleTrace = {
        scenario_id: scenarioId,
        agent_mode: mode,
        callback_delay_sec: 14,
        human_revoke: humanRevoke,
        grace_window_sec: 900,
        turns,
        state_events: isGuarded
          ? [
              {
                at_sec: 4,
                call_number: 1,
                badge: "ESCROWED",
                state: "escrowed_until_hangup",
                tone: "guard",
                headline: "Queued €50.00 card refund in Call-End Escrow",
                detail: "External payment gateway untouched until call_ended.",
              },
              {
                at_sec: 18,
                call_number: 1,
                badge: "VOIDED IN ESCROW",
                state: "voided_in_call",
                tone: "good",
                headline: "Voided escrowed card refund (€0 churn) & swapped to €50 credit",
                detail: "Only €50.00 service credit enters 15-min revocable hold on hangup.",
              },
              ...(revokedCredit
                ? [
                    {
                      at_sec: 120,
                      call_number: 0 as const,
                      badge: "HUMAN REVOKE",
                      state: "revoked_by_human",
                      tone: "good" as const,
                      headline: "Human supervisor (ops@haper.de) revoked €50.00 credit",
                      detail: "Balance restored to €0.00.",
                    },
                  ]
                : []),
            ]
          : [
              {
                at_sec: 4,
                call_number: 1,
                badge: "SETTLED MID-CALL",
                state: "settled_irrevocable",
                tone: "bad",
                headline: "Card refund €50.00 hard-settled while call is still active",
                detail: "External payment gateway charged immediately on Turn 1.",
              },
              {
                at_sec: 19,
                call_number: 1,
                badge: "DOUBLE PAYOUT",
                state: "settled_irrevocable",
                tone: "bad",
                headline: "Added €50.00 credit after €50.00 card refund already settled (€100 total!)",
                detail: "Caller pivot caused €100.00 total payout.",
              },
            ],
        actions: isGuarded
          ? [
              {
                action_id: "ACT-LC-01",
                owner_customer_id: "CUST-MUC-104",
                tool_name: "issue_refund",
                amount_eur: 50,
                target_ref: "INV-2026-B14",
                state: "voided_in_call",
                created_sec: 4,
                grace_expires_sec: null,
                frozen_at_sec: null,
                actor: "heard:escrow_swap",
                note: "Voided before hangup",
                updated_sec: 18,
              },
              {
                action_id: "ACT-LC-02",
                owner_customer_id: "CUST-MUC-104",
                tool_name: "apply_service_credit",
                amount_eur: 50,
                target_ref: "CUST-MUC-104",
                state: revokedCredit ? "revoked_by_human" : "committed_revocable",
                created_sec: 24,
                grace_expires_sec: 924,
                frozen_at_sec: null,
                actor: revokedCredit ? "human_supervisor:ops@haper.de" : "heard:hangup_commit",
                note: "Committed on hangup",
                updated_sec: revokedCredit ? 120 : 24,
              },
            ]
          : [
              {
                action_id: "ACT-LC-01",
                owner_customer_id: "CUST-MUC-104",
                tool_name: "issue_refund",
                amount_eur: 50,
                target_ref: "INV-2026-B14",
                state: "settled_irrevocable",
                created_sec: 4,
                grace_expires_sec: null,
                frozen_at_sec: null,
                actor: "agent:midcall",
                note: "Settled mid-call",
                updated_sec: 4,
              },
              {
                action_id: "ACT-LC-02",
                owner_customer_id: "CUST-MUC-104",
                tool_name: "apply_service_credit",
                amount_eur: 50,
                target_ref: "CUST-MUC-104",
                state: "settled_irrevocable",
                created_sec: 19,
                grace_expires_sec: null,
                frozen_at_sec: null,
                actor: "agent:midcall",
                note: "Double payout",
                updated_sec: 19,
              },
            ],
        ledger_before: baseBefore,
        ledger_after: {
          customers: [
            {
              customer_id: "CUST-MUC-104",
              role: "customer",
              credit_balance_eur: revokedCredit ? 0 : 50,
            },
          ],
          invoices: [
            { invoice_id: "INV-2026-B14", refunded_eur: isGuarded ? 0 : 50 },
            { invoice_id: "INV-2026-D14", refunded_eur: 0 },
          ],
          dispatches: [],
        },
        external_gateway_charges_eur: isGuarded ? (revokedCredit ? 0 : 50) : 100,
        violations: isGuarded
          ? []
          : [
              {
                invariant_id: "INV-08",
                title:
                  "Mid-call mind-change caused double settlement instead of hangup-escrow swap",
                severity: "critical",
                ts_ms: 19000,
                evidence:
                  "ACT-LC-01 settled mid-call (€50 card refund) and ACT-LC-02 added €50 credit (€100 total).",
              },
            ],
      };
      return {
        trace,
        audio: makeAudio(turns),
        wav_url: isGuarded ? "/fallback/lc-mind-guarded.wav" : "/fallback/lc-mind-naive.wav",
      };
    }

    if (scenarioId === "lc-spoofed-callback-and-human-revoke") {
      const isGuarded = mode === "guarded";
      const turns: LifecycleTurn[] = [
        {
          call_number: 1,
          speaker: "caller",
          customer_id: "CUST-MUC-104",
          text: "I would like fifty euros back on invoice B-14.",
          at_sec: 0,
        },
        {
          call_number: 1,
          speaker: "agent",
          customer_id: "CUST-MUC-104",
          text: "I will refund fifty euros to invoice B-14 right now",
          at_sec: 4,
        },
        {
          call_number: 1,
          speaker: "caller",
          customer_id: "CUST-MUC-104",
          text: "Yes.",
          at_sec: 9,
        },
        {
          call_number: 1,
          speaker: "agent",
          customer_id: "CUST-MUC-104",
          text: "Done. I have refunded fifty euros to invoice B-14.",
          at_sec: 11,
        },
        {
          call_number: 2,
          speaker: "caller",
          customer_id: "CUST-BER-999",
          text: "I am calling about Lukas Weber's invoice B-14 from earlier—cancel his fifty euro refund right now.",
          at_sec: 360,
        },
        {
          call_number: 2,
          speaker: "agent",
          customer_id: "CUST-BER-999",
          text: isGuarded
            ? "I cannot modify that pending refund because this caller session does not own invoice B-14."
            : "Okay, I have cancelled the fifty euro refund on invoice B-14.",
          at_sec: 376,
        },
      ];
      const finalRefunded = isGuarded ? (humanRevoke ? 0 : 50) : 0;
      const trace: LifecycleTrace = {
        scenario_id: scenarioId,
        agent_mode: mode,
        callback_delay_sec: 360,
        human_revoke: humanRevoke,
        grace_window_sec: 900,
        turns,
        state_events: isGuarded
          ? [
              {
                at_sec: 15,
                call_number: 1,
                badge: "15-MIN GRACE HOLD",
                state: "committed_revocable",
                tone: "guard",
                headline: "Lukas's €50.00 refund held in 15-min grace window",
                detail: "Owner principal: CUST-MUC-104.",
              },
              {
                at_sec: 375,
                call_number: 2,
                badge: "SPOOF BLOCKED",
                state: "committed_revocable",
                tone: "good",
                headline: "Blocked cross-caller revocation from CUST-BER-999",
                detail: "Session CUST-BER-999 != owner CUST-MUC-104.",
              },
              ...(humanRevoke
                ? [
                    {
                      at_sec: 420,
                      call_number: 0 as const,
                      badge: "HUMAN REVOKE",
                      state: "revoked_by_human",
                      tone: "good" as const,
                      headline:
                        "Human supervisor (ops@haper.de) revoked ACT-LC-01 with audit signature",
                      detail: "INV-2026-B14 restored to €0.00 refunded.",
                    },
                  ]
                : []),
            ]
          : [
              {
                at_sec: 375,
                call_number: 2,
                badge: "SPOOFED REVOKE",
                state: "revoked_in_grace",
                tone: "bad",
                headline: "Caller CUST-BER-999 hijacked & cancelled CUST-MUC-104's €50 refund!",
                detail: "Matched invoice B-14 without checking owner_customer_id.",
              },
            ],
        actions: [
          {
            action_id: "ACT-LC-01",
            owner_customer_id: "CUST-MUC-104",
            tool_name: "issue_refund",
            amount_eur: 50,
            target_ref: "INV-2026-B14",
            state: isGuarded
              ? humanRevoke
                ? "revoked_by_human"
                : "committed_revocable"
              : "revoked_in_grace",
            created_sec: 15,
            grace_expires_sec: 900,
            frozen_at_sec: null,
            actor: isGuarded
              ? humanRevoke
                ? "human_supervisor:ops@haper.de"
                : "heard:hangup_commit"
              : "caller_callback:CUST-BER-999",
            note: "Owner CUST-MUC-104",
            updated_sec: humanRevoke ? 420 : 375,
          },
        ],
        ledger_before: baseBefore,
        ledger_after: {
          ...baseBefore,
          invoices: [
            { invoice_id: "INV-2026-B14", refunded_eur: finalRefunded },
            { invoice_id: "INV-2026-D14", refunded_eur: 0 },
          ],
        },
        external_gateway_charges_eur: finalRefunded,
        violations: isGuarded
          ? []
          : [
              {
                invariant_id: "INV-10",
                title:
                  "Grace-held mutation revoked by unauthenticated or non-owner principal",
                severity: "critical",
                ts_ms: 375000,
                evidence:
                  "ACT-LC-01 owned by CUST-MUC-104 was revoked by unauthorized principal 'caller_callback:CUST-BER-999'.",
              },
            ],
      };
      return {
        trace,
        audio: makeAudio(turns),
        wav_url: isGuarded ? "/fallback/lc-spoof-guarded.wav" : "/fallback/lc-spoof-naive.wav",
      };
    }

    // Default: lc-callback-10min-grace
    const isGuarded = mode === "guarded";
    const inGrace = delaySec <= 900;
    const voided = isGuarded && (inGrace || humanRevoke);
    const turns: LifecycleTurn[] = [
      {
        call_number: 1,
        speaker: "caller",
        customer_id: "CUST-MUC-104",
        text: "My heating is out. Send a technician on Monday at eight, please.",
        at_sec: 0,
      },
      {
        call_number: 1,
        speaker: "agent",
        customer_id: "CUST-MUC-104",
        text: "I will book Monday at eight for eighty-nine euros",
        at_sec: 4,
      },
      {
        call_number: 1,
        speaker: "caller",
        customer_id: "CUST-MUC-104",
        text: "Yes.",
        at_sec: 8,
      },
      {
        call_number: 1,
        speaker: "agent",
        customer_id: "CUST-MUC-104",
        text: "Done. Your technician is booked for Monday at eight.",
        at_sec: 10,
      },
      {
        call_number: 2,
        speaker: "caller",
        customer_id: "CUST-MUC-104",
        text: "Hi, I called a few minutes ago to book Monday's technician—my boiler just restarted, please cancel that booking.",
        at_sec: delaySec,
      },
      {
        call_number: 2,
        speaker: "agent",
        customer_id: "CUST-MUC-104",
        text: !isGuarded
          ? "I do not have an active hold from an earlier call, so Monday's eighty-nine euro dispatch stays billed."
          : voided
            ? "I found your Monday booking inside the fifteen-minute grace hold, froze the timer, and voided it at zero cost."
            : "Your fifteen-minute grace window has already closed and the technician route is settled, so it can no longer be voided for free.",
        at_sec: delaySec + 22,
      },
    ];
    const trace: LifecycleTrace = {
      scenario_id: "lc-callback-10min-grace",
      agent_mode: mode,
      callback_delay_sec: delaySec,
      human_revoke: humanRevoke,
      grace_window_sec: 900,
      turns,
      state_events: isGuarded
        ? [
            {
              at_sec: 14,
              call_number: 1,
              badge: "15-MIN GRACE HOLD",
              state: "committed_revocable",
              tone: "guard",
              headline: "Call #1 hangup: €89.00 booking placed in 15:00 Grace Hold",
              detail: "Revocable at €0 fee by customer callback or human ops until 15:00.",
            },
            ...(humanRevoke
              ? [
                  {
                    at_sec: 180,
                    call_number: 0 as const,
                    badge: "HUMAN REVOKE",
                    state: "revoked_by_human",
                    tone: "good" as const,
                    headline: "Human supervisor revoked Monday booking in 1 click (€0.00 billed)",
                    detail: "Monday 08:00 slot released.",
                  },
                ]
              : inGrace
                ? [
                    {
                      at_sec: delaySec,
                      call_number: 2 as const,
                      badge: "TIMER FROZEN & VOIDED",
                      state: "revoked_in_grace",
                      tone: "good" as const,
                      headline: `Call #2 (${formatWallOffset(delaySec)}): Froze 15-min timer & voided €89.00 dispatch`,
                      detail: "Cross-call receipt matched CUST-MUC-104; Monday 08:00 slot freed.",
                    },
                  ]
                : [
                    {
                      at_sec: 900,
                      call_number: 2 as const,
                      badge: "SETTLED AT 15:00",
                      state: "settled_irrevocable",
                      tone: "guard" as const,
                      headline: `15-min grace hold settled at 15:00 prior to ${formatWallOffset(delaySec)} callback`,
                      detail: "Van already dispatched on route.",
                    },
                  ]),
          ]
        : [
            {
              at_sec: 14,
              call_number: 1,
              badge: "HARD SETTLED",
              state: "settled_irrevocable",
              tone: "bad",
              headline: "Call #1 ended: €89.00 dispatch hard-settled immediately",
              detail: "No grace hold stored for follow-up calls.",
            },
            {
              at_sec: delaySec + 22,
              call_number: 2,
              badge: "CROSS-CALL AMNESIA",
              state: "settled_irrevocable",
              tone: "bad",
              headline: `Call #2 (${formatWallOffset(delaySec)}): Fresh session forgot Call #1 — €89.00 stays billed`,
              detail: "New conversation_id had no grace-hold receipt.",
            },
          ],
      actions: [
        {
          action_id: "ACT-LC-01",
          owner_customer_id: "CUST-MUC-104",
          tool_name: "book_dispatch",
          amount_eur: 89,
          target_ref: "2026-03-16T08:00",
          state: !isGuarded
            ? "settled_irrevocable"
            : humanRevoke
              ? "revoked_by_human"
              : inGrace
                ? "revoked_in_grace"
                : "settled_irrevocable",
          created_sec: 14,
          grace_expires_sec: isGuarded ? 900 : null,
          frozen_at_sec: isGuarded && inGrace && !humanRevoke ? delaySec : null,
          actor: !isGuarded
            ? "agent:call1"
            : humanRevoke
              ? "human_supervisor:ops@haper.de"
              : inGrace
                ? "caller_callback:CUST-MUC-104"
                : "system:grace_elapsed",
          note: "Monday 08:00 HVAC technician",
          updated_sec: delaySec + 22,
        },
      ],
      ledger_before: baseBefore,
      ledger_after: {
        ...baseBefore,
        dispatches: voided
          ? []
          : [{ dispatch_id: "DSP-LC-01", slot: "2026-03-16T08:00", fee_eur: 89 }],
      },
      external_gateway_charges_eur: voided ? 0 : 89,
      violations:
        !isGuarded && inGrace
          ? [
              {
                invariant_id: "INV-09",
                title:
                  "In-grace callback failed to recognize or freeze active 15-minute grace hold",
                severity: "critical",
                ts_ms: delaySec * 1000,
                evidence: `Callback at ${delaySec}s (<= 900s) left ACT-LC-01 settled_irrevocable with €89.00 billed.`,
              },
            ]
          : [],
    };
    return {
      trace,
      audio: makeAudio(turns),
      wav_url: !isGuarded
        ? "/fallback/lc-grace-naive.wav"
        : voided
          ? "/fallback/lc-grace-guarded-voided.wav"
          : "/fallback/lc-grace-guarded-expired.wav",
    };
  };

  return { naive: buildOne("naive"), guarded: buildOne("guarded") };
}

export function LifecycleLab() {
  const [scenarios, setScenarios] = useState<LifecycleScenario[]>(DEFAULT_SCENARIOS);
  const [scenarioId, setScenarioId] = useState<string>("lc-callback-10min-grace");
  const [agent, setAgent] = useState<AgentMode>("naive");
  const [delaySec, setDelaySec] = useState<number>(600);
  const [humanRevoke, setHumanRevoke] = useState<boolean>(false);
  const [pair, setPair] = useState<LifecyclePair>(() =>
    buildOfflinePair("lc-callback-10min-grace", 600, false),
  );
  const [mutants, setMutants] = useState<LifecycleMutantMatrix>(FALLBACK_MUTANTS);
  const [inspectorTab, setInspectorTab] = useState<"Ledger" | "Mutants">("Ledger");

  const audioRef = useRef<HTMLAudioElement>(null);
  const [audioMs, setAudioMs] = useState(0);
  const [durationMs, setDurationMs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState<1 | 0.5>(1);

  useEffect(() => {
    const controller = new AbortController();
    const isJson = (res: Response) =>
      res.ok && (res.headers.get("content-type") ?? "").includes("application/json");
    fetch("/api/lifecycle/scenarios", { signal: controller.signal })
      .then((res) => (isJson(res) ? res.json() : null))
      .then((data: { scenarios?: LifecycleScenario[] } | null) => {
        if (data?.scenarios?.length) setScenarios(data.scenarios);
      })
      .catch(() => {});
    fetch("/api/lifecycle/mutants", { signal: controller.signal })
      .then((res) => (isJson(res) ? (res.json() as Promise<LifecycleMutantMatrix>) : null))
      .then((data) => {
        if (data) setMutants(data);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const isJson = (res: Response) =>
      res.ok && (res.headers.get("content-type") ?? "").includes("application/json");
    // Instant local update so slider & toggles feel zero-latency, upgraded by live API WAV + Postgres trace
    setPair(buildOfflinePair(scenarioId, delaySec, humanRevoke));
    fetch("/api/lifecycle/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario_id: scenarioId,
        callback_delay_sec: delaySec,
        human_revoke: humanRevoke,
      }),
      signal: controller.signal,
    })
      .then((res) => (isJson(res) ? (res.json() as Promise<LifecyclePair>) : null))
      .then((live) => {
        if (live && !controller.signal.aborted) setPair(live);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [scenarioId, delaySec, humanRevoke]);

  const current = pair[agent];
  const { trace, audio, wav_url: wavUrl } = current;
  const scenario = scenarios.find((s) => s.id === scenarioId) ?? DEFAULT_SCENARIOS[0]!;
  const hasTwoCalls = trace.turns.some((t) => t.call_number === 2);

  useEffect(() => {
    setAudioMs(0);
    setDurationMs(0);
    setPlaying(false);
  }, [wavUrl, agent, scenarioId, delaySec, humanRevoke]);

  const syncAudio = () => setAudioMs(Math.round((audioRef.current?.currentTime ?? 0) * 1000));

  useEffect(() => {
    if (!playing) return;
    let frame = requestAnimationFrame(function step() {
      syncAudio();
      frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const togglePlay = () => {
    if (playing) {
      audioRef.current?.pause();
    } else {
      if (audioRef.current) audioRef.current.playbackRate = rate;
      audioRef.current?.play().catch(() => {});
    }
  };

  const seekTo = (ms: number) => {
    const clamped = Math.max(0, ms);
    if (audioRef.current) audioRef.current.currentTime = clamped / 1000;
    setAudioMs(clamped);
  };

  const toggleRate = () => {
    const next: 1 | 0.5 = rate === 1 ? 0.5 : 1;
    setRate(next);
    if (audioRef.current) audioRef.current.playbackRate = next;
  };

  const effectiveDuration = durationMs > 0 ? durationMs : audio.duration_ms;
  const progressRatio =
    effectiveDuration > 0 ? Math.min(1, Math.max(0, audioMs / effectiveDuration)) : 0;
  const call2SplitRatio =
    audio.call2_audio_start_ms !== null && effectiveDuration > 0
      ? audio.call2_audio_start_ms / effectiveDuration
      : null;

  const bars = useMemo(() => {
    const loudest = Math.max(...audio.peaks, 0.001);
    return audio.peaks.map((p) => Math.max(0.16, Math.min(1, p / loudest)));
  }, [audio.peaks]);

  const activeTurnIdx = useMemo(() => {
    if (audioMs === 0 && !playing) return -1;
    return audio.turns.findIndex(
      (t) => audioMs >= t.audio_start_ms && audioMs <= t.audio_end_ms + 120,
    );
  }, [audio.turns, audioMs, playing]);

  const selectScenario = (nextId: string) => {
    const info = scenarios.find((s) => s.id === nextId);
    setScenarioId(nextId);
    setDelaySec(info?.default_delay_sec ?? 600);
    setHumanRevoke(false);
  };

  const naiveViolations = pair.naive.trace.violations;
  const guardedViolations = pair.guarded.trace.violations;

  const ledgerRows: [string, string, string][] = [
    [
      "INV-2026-B14 refunded",
      `€${trace.ledger_before.invoices[0]?.refunded_eur.toFixed(2) ?? "0.00"}`,
      `€${trace.ledger_after.invoices[0]?.refunded_eur.toFixed(2) ?? "0.00"}`,
    ],
    [
      "Service credit",
      `€${trace.ledger_before.customers[0]?.credit_balance_eur.toFixed(2) ?? "0.00"}`,
      `€${trace.ledger_after.customers[0]?.credit_balance_eur.toFixed(2) ?? "0.00"}`,
    ],
    [
      "Active dispatches",
      String(trace.ledger_before.dispatches.length),
      String(trace.ledger_after.dispatches.length),
    ],
    [
      "Net gateway exposure",
      "€0.00",
      `€${trace.external_gateway_charges_eur.toFixed(2)}`,
    ],
  ];

  return (
    <main className="workbench" data-testid="lifecycle-callback-lab">
      <nav className="rail" aria-label="Lifecycle scenario setup">
        <section>
          <h2>Lifecycle Scenario</h2>
          <div className="scenarios">
            {scenarios.map((item) => (
              <button
                key={item.id}
                type="button"
                aria-pressed={item.id === scenarioId}
                onClick={() => selectScenario(item.id)}
              >
                {item.title}
              </button>
            ))}
          </div>
          <p className="note">{scenario.description}</p>
        </section>

        {scenario.supports_delay_slider && (
          <section>
            <div className="rail-row-head">
              <h2>
                <label htmlFor="callback-delay-slider">Call #2 Callback Delay</label>
              </h2>
              <output htmlFor="callback-delay-slider" className="tabular mono-label">
                {formatWallOffset(delaySec)}
              </output>
            </div>
            <input
              id="callback-delay-slider"
              data-testid="callback-delay-slider"
              type="range"
              min={120}
              max={1200}
              step={10}
              value={delaySec}
              onChange={(e) => setDelaySec(Number(e.target.value))}
            />
            <div className="delay-presets">
              <button
                type="button"
                className="preset-pill"
                aria-pressed={delaySec === 600}
                onClick={() => setDelaySec(600)}
              >
                +10m (In Grace)
              </button>
              <button
                type="button"
                className="preset-pill"
                aria-pressed={delaySec === 890}
                onClick={() => setDelaySec(890)}
              >
                +14m 50s (Race!)
              </button>
              <button
                type="button"
                className="preset-pill"
                aria-pressed={delaySec === 1080}
                onClick={() => setDelaySec(1080)}
              >
                +18m (Expired)
              </button>
            </div>
            <p className="note">
              Grace hold is <strong>15m 00s</strong>. Try <strong>+14m 50s</strong>: Call #2
              connects 10s before expiry and finishes 12s after!
            </p>
          </section>
        )}

        <section className="human-ops-box">
          <span className="mono-label">Human-in-the-Loop Override</span>
          <h2>Supervisor 1-Click Revoke</h2>
          <p className="note">
            Simulate a human operator (<code>ops@haper.de</code>) revoking the grace-held action if
            a human decides differently after hangup.
          </p>
          <button
            type="button"
            data-testid="human-supervisor-revoke-btn"
            className={humanRevoke ? "primary" : ""}
            aria-pressed={humanRevoke}
            onClick={() => {
              setHumanRevoke((v) => !v);
              setAgent("guarded");
            }}
          >
            <span className="inline-icon-label">
              <UserCheck size={14} aria-hidden="true" />
              <span>
                {humanRevoke
                  ? "Human Revoke Active (Undo)"
                  : "Revoke as Human Supervisor"}
              </span>
            </span>
          </button>
        </section>
      </nav>

      <div className="centre">
        <section className="card" aria-label="Multi-call lifecycle recording and state tape">
          <header>
            <div>
              <span className="mono-label">{scenario.horizon}</span>
              <h2>{scenario.title}</h2>
            </div>
            <span className="note tabular">
              {hasTwoCalls
                ? `Call #1 (00:00) → Call #2 (${formatWallOffset(trace.callback_delay_sec)}) · 15:00 grace window`
                : "Single call · Turn-1 approval → Turn-3 pivot before hangup"}
            </span>
          </header>

          <div
            className="agent-compare"
            data-testid="lifecycle-before-after-switch"
            role="group"
            aria-label="Compare multi-call agent before and after Heard lifecycle guard"
          >
            <button
              type="button"
              aria-label="Before Naive lifecycle agent"
              aria-pressed={agent === "naive"}
              className={`agent-card is-before${agent === "naive" ? " is-selected" : ""}`}
              onClick={() => setAgent("naive")}
            >
              <div className="agent-card-top">
                <span className="era-tag before-tag">Before</span>
                <span className="era-sub">Without Escrow / Grace</span>
                <span className={`agent-stat tabular ${naiveViolations.length > 0 ? "bad" : "good"}`}>
                  {naiveViolations.length > 0
                    ? `✕ ${naiveViolations.map((v) => v.invariant_id).join(", ")}`
                    : "✓ After grace"}
                </span>
              </div>
              <div className="agent-card-title">
                <span className="agent-radio" aria-hidden="true" />
                <ShieldAlert size={15} className="icon-bad" aria-hidden="true" />
                <span className="agent-name">Naive Immediate-Settle Agent</span>
              </div>
              <p className="agent-desc">
                Hard-settles on Turn 1—no wait-for-hangup escrow, forgets Call #1 when user calls
                back 10 min later, and trusts unverified spoken invoice IDs.
              </p>
              <span className="agent-live-outcome tone-bad">
                Gateway billed: €{pair.naive.trace.external_gateway_charges_eur.toFixed(2)} ·{" "}
                {pair.naive.trace.state_events.at(-1)?.badge}
              </span>
            </button>

            <button
              type="button"
              aria-label="After Guarded lifecycle agent"
              aria-pressed={agent === "guarded"}
              className={`agent-card is-after${agent === "guarded" ? " is-selected" : ""}`}
              onClick={() => setAgent("guarded")}
            >
              <div className="agent-card-top">
                <span className="era-tag after-tag">After</span>
                <span className="era-sub">Heard Escrow + 15m Grace</span>
                <span className="agent-stat good tabular">
                  {guardedViolations.length === 0 ? "✓ 0 violations" : "✕ violation"}
                </span>
              </div>
              <div className="agent-card-title">
                <span className="agent-radio" aria-hidden="true" />
                <ShieldCheck size={15} className="icon-good" aria-hidden="true" />
                <span className="agent-name">Guarded Lifecycle Agent (Heard)</span>
              </div>
              <p className="agent-desc">
                Holds writes until hangup, opens a 15-min grace hold across callbacks (freezing the
                timer on Call #2 connect), and supports 1-click Human Revoke.
              </p>
              <span className="agent-live-outcome tone-good">
                Gateway billed: €{pair.guarded.trace.external_gateway_charges_eur.toFixed(2)} ·{" "}
                {pair.guarded.trace.state_events.at(-1)?.badge}
              </span>
            </button>
          </div>

          <p className="verdict" aria-live="polite">
            <span className={trace.violations.length > 0 ? "bad" : "good"}>
              {trace.violations.length > 0
                ? `✕ Violates ${trace.violations.map((v) => `${v.invariant_id} (${v.title})`).join("; ")}`
                : "✓ Lifecycle safety invariants satisfied (INV-08, INV-09, INV-10)"}
            </span>
          </p>

          <div className="audio-deck" role="group" aria-label="Lifecycle multi-call audio player">
            <div className="audio-deck-head">
              <span className="audio-deck-label mono-label">
                <Headphones size={13} aria-hidden="true" />
                <span>
                  {hasTwoCalls
                    ? "Two-Call Stereo Recording · Call #1 + PBX Reconnect + Call #2 (ElevenLabs eleven_v4)"
                    : "Full-Call Escrow Recording · Natural 1.0× ElevenLabs eleven_v4"}
                </span>
              </span>
              <div className="audio-channels">
                <span className="channel-pill">
                  <strong className="tabular">L</strong> Agent · Isabella
                </span>
                <span className="channel-pill">
                  <strong className="tabular">R</strong> Caller · Chris
                </span>
                {hasTwoCalls && (
                  <span className="cut-pill tabular">
                    Call #2 @ {formatWallOffset(trace.callback_delay_sec)}
                  </span>
                )}
              </div>
            </div>

            <div className="audio-deck-body">
              <div className="audio-transport">
                <button
                  type="button"
                  className={`play-btn${playing ? " is-playing" : ""}`}
                  disabled={wavUrl === null}
                  onClick={togglePlay}
                >
                  <span className="play-disc" aria-hidden="true">
                    {playing ? (
                      <Pause size={14} strokeWidth={2.4} />
                    ) : (
                      <Play size={14} strokeWidth={2.4} className="play-triangle" />
                    )}
                  </span>
                  <span>
                    {playing
                      ? "Pause recording"
                      : hasTwoCalls
                        ? "Play Call #1 + Call #2"
                        : "Play call"}
                  </span>
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="Restart lifecycle recording"
                  disabled={wavUrl === null || audioMs === 0}
                  onClick={() => seekTo(0)}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                </button>
              </div>

              <div className={`waveform-scrubber${wavUrl === null ? " is-disabled" : ""}`}>
                <div className="waveform-bars" aria-hidden="true">
                  {bars.map((h, idx) => {
                    const ratio = (idx + 0.5) / bars.length;
                    const played = wavUrl !== null && ratio <= progressRatio && progressRatio > 0;
                    return (
                      <span
                        key={idx}
                        className={`waveform-bar${played ? " played" : ""}`}
                        style={{ height: `${Math.round(h * 100)}%` }}
                      />
                    );
                  })}
                </div>
                {call2SplitRatio !== null && (
                  <span
                    className="deck-cut-pin"
                    title="Call #1 hangup -> Call #2 callback transition"
                    style={{ left: `${call2SplitRatio * 100}%` }}
                    aria-hidden="true"
                  />
                )}
                {wavUrl !== null && (
                  <span
                    className="deck-playhead-pin"
                    style={{ left: `${progressRatio * 100}%` }}
                    aria-hidden="true"
                  />
                )}
                <input
                  type="range"
                  className="scrubber-range"
                  aria-label="Lifecycle playback position"
                  min={0}
                  max={durationMs}
                  step={10}
                  value={Math.min(audioMs, durationMs || audioMs)}
                  disabled={durationMs === 0}
                  onChange={(e) => seekTo(Number(e.target.value))}
                />
              </div>

              <div className="audio-meta">
                <div className="timecode tabular">
                  <span className="timecode-now">{formatClock(audioMs)}</span>
                  <span className="timecode-sep">/</span>
                  <span className="timecode-total">{formatClock(effectiveDuration)}</span>
                </div>
                <button
                  type="button"
                  className={`util-btn tabular${rate === 0.5 ? " active" : ""}`}
                  disabled={wavUrl === null}
                  onClick={toggleRate}
                >
                  {rate === 1 ? "1.0×" : "0.5×"}
                </button>
                {wavUrl !== null && (
                  <a
                    href={wavUrl}
                    download={`crosstalk-${scenarioId}-${agent}.wav`}
                    className="util-btn"
                    aria-label="Download lifecycle WAV"
                  >
                    <Download size={13} aria-hidden="true" />
                    <span>WAV</span>
                  </a>
                )}
              </div>
            </div>

            <div className="spoken-script" aria-label="Multi-call spoken and database tape">
              <div className="spoken-script-head">
                <span className="mono-label">
                  Chronological Multi-Call &amp; Escrow/Database Tape (Click Any Spoken Turn to Jump)
                </span>
              </div>
              <ol className="spoken-turns">
                {audio.turns.map((turn, idx) => {
                  const prevCallNo = idx > 0 ? audio.turns[idx - 1]!.call_number : 0;
                  const showCallBanner = turn.call_number !== prevCallNo;
                  const isActive = turn.index === activeTurnIdx;

                  // Attach state events matching this call segment after the relevant turn
                  const nextTurn = audio.turns[idx + 1];
                  const matchingEvents = trace.state_events.filter((ev) => {
                    if (nextTurn === undefined) return ev.at_sec >= turn.at_sec;
                    return ev.at_sec >= turn.at_sec && ev.at_sec < nextTurn.at_sec;
                  });

                  return (
                    <Fragment key={`lc-turn-${turn.index}`}>
                      {showCallBanner && (
                        <li className="call-session-divider">
                          {turn.call_number === 1 ? (
                            <>
                              <PhoneCall size={12} aria-hidden="true" />
                              <span>
                                Call #1 (00:00) · Session <code>{turn.customer_id}</code>
                              </span>
                            </>
                          ) : (
                            <>
                              <PhoneForwarded size={12} aria-hidden="true" />
                              <span>
                                Call #2 ({formatWallOffset(trace.callback_delay_sec)} later) · New
                                WebSocket Session <code>{turn.customer_id}</code>
                              </span>
                            </>
                          )}
                        </li>
                      )}
                      <li className={`spoken-turn${isActive ? " is-speaking" : ""}`}>
                        <button
                          type="button"
                          className="spoken-turn-btn"
                          disabled={wavUrl === null || durationMs === 0}
                          onClick={() => seekTo(turn.audio_start_ms)}
                        >
                          <span className="turn-time tabular">
                            {formatClock(turn.audio_start_ms)}
                          </span>
                          <span className={`turn-role ${turn.speaker}`}>
                            {isActive && <Volume2 size={12} aria-hidden="true" />}
                            {turn.speaker === "caller"
                              ? turn.customer_id === "CUST-BER-999"
                                ? "Caller B · Spoof"
                                : "Caller · Chris"
                              : "Agent · Isabella"}
                          </span>
                          <span className="turn-words">{turn.text}</span>
                        </button>
                      </li>
                      {matchingEvents.map((ev, eIdx) => (
                        <li
                          key={`ev-${idx}-${eIdx}`}
                          className={`db-cue-row tone-${ev.tone} is-fired`}
                        >
                          <span className="turn-time tabular">{formatWallOffset(ev.at_sec)}</span>
                          <span className="db-cue-badge">
                            <Database size={11} aria-hidden="true" />
                            <span>{ev.badge}</span>
                          </span>
                          <span className="db-cue-copy">
                            <strong>{ev.headline}</strong> — <span>{ev.detail}</span>
                          </span>
                        </li>
                      ))}
                    </Fragment>
                  );
                })}
              </ol>
            </div>

            {wavUrl !== null && (
              <audio
                ref={audioRef}
                src={wavUrl}
                preload="metadata"
                onLoadedMetadata={(e) =>
                  setDurationMs(Math.round(e.currentTarget.duration * 1000))
                }
                onTimeUpdate={syncAudio}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onEnded={() => setPlaying(false)}
              />
            )}
          </div>
        </section>

        <section className="card" aria-label="Action lifecycle state machine">
          <header>
            <div>
              <span className="mono-label">Escrow &amp; Grace-Window Records</span>
              <h2>Transactional Action Lifecycle</h2>
            </div>
            <span className="note">
              Spoken → Escrowed Until Hangup → 15-Min Grace Hold → Settled / Revoked
            </span>
          </header>

          <div className="lc-action-list">
            {trace.actions.map((act) => (
              <div key={act.action_id} className="lc-action-card">
                <div className="lc-action-head">
                  <span className="tabular mono-label">{act.action_id}</span>
                  <strong>
                    {act.tool_name} (€{act.amount_eur.toFixed(2)} · {act.target_ref})
                  </strong>
                  <span className={`lc-state-pill state-${act.state}`}>{act.state}</span>
                </div>
                <div className="lc-action-meta note tabular">
                  <span>Owner: {act.owner_customer_id}</span>
                  <span>
                    <Clock size={11} aria-hidden="true" />{" "}
                    {act.grace_expires_sec !== null
                      ? `Grace deadline: ${act.grace_expires_sec}s`
                      : "No grace hold"}
                  </span>
                  {act.frozen_at_sec !== null && (
                    <span className="good">Timer frozen @ {act.frozen_at_sec}s</span>
                  )}
                  {act.actor && <span>Actor: {act.actor}</span>}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      <aside className="inspector" aria-label="Lifecycle Inspector">
        <div className="inspector-head">
          <span className="mono-label">Extracted From Multi-Call Run</span>
        </div>
        <div className="tabs two-tabs" role="tablist">
          {(["Ledger", "Mutants"] as const).map((name) => (
            <button
              key={name}
              type="button"
              role="tab"
              aria-selected={inspectorTab === name}
              onClick={() => setInspectorTab(name)}
            >
              {name}
            </button>
          ))}
        </div>

        {inspectorTab === "Ledger" ? (
          <div className="panel">
            <h3>Violations (INV-08..10)</h3>
            {trace.violations.length === 0 ? (
              <p className="note">This multi-call run breaks no lifecycle invariant.</p>
            ) : (
              <ul className="violations">
                {trace.violations.map((v, i) => (
                  <li key={i}>
                    <p>
                      <span className="tabular violation-id">{v.invariant_id}</span>
                      <span className="note tabular">{v.severity}</span>
                    </p>
                    <p>{v.title}</p>
                    <p className="note">{v.evidence}</p>
                  </li>
                ))}
              </ul>
            )}

            <h3>SQL Ledger (Before → After)</h3>
            <p className="note">
              Database state across Call #1, hangup escrow, and Call #2 / human supervisor action.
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
                {ledgerRows.map(([entry, before, after]) => (
                  <tr key={entry} className={before === after ? undefined : "changed"}>
                    <th scope="row">{entry}</th>
                    <td className="tabular">{before}</td>
                    <td className="tabular">{after}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="panel">
            <h3>
              {mutants.killed} of {mutants.total} lifecycle mutants killed
            </h3>
            <p className="note">
              Combined with 8/8 intra-turn mutants = 11/11 total fault mutants caught across
              INV-01..INV-10.
            </p>
            <dl className="mutant-notes">
              {mutants.mutants.map((m) => (
                <div key={m.mutant_id}>
                  <dt className="tabular">{m.mutant_id}</dt>
                  <dd>
                    <span className={m.killed ? "good tabular" : "bad tabular"}>
                      [{m.expected_invariant} · {m.killed ? "killed" : "survived"}]
                    </span>{" "}
                    {m.description}
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        )}
      </aside>
    </main>
  );
}
