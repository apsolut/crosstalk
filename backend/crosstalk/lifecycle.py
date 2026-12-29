"""Horizon 2 & 3 Multi-Call Transactional Lifecycle Harness (`Confirmed != Settled`).

Extends Crosstalk beyond single-turn millisecond barge-in races (`INV-01..07`) to cover:
- Call-End Commit Escrow (`escrowed_until_hangup -> voided_in_call | committed_revocable`)
- 15-Minute Cross-Call Grace Window + Callback Timer Freeze (`committed_revocable -> revoked_in_grace | settled_irrevocable`)
- Authenticated Caller / Human Supervisor 1-Click Revocation (`revoked_by_human`)
- Formal Invariants `INV-08`, `INV-09`, `INV-10` and Fault Mutants `MUT-09`, `MUT-10`, `MUT-11`

Runs deterministically against both SQLite and PostgreSQL 16 via `HaperLedger`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from sqlalchemy import BigInteger, Column, Float, MetaData, String, Table, Text, delete, insert, select, update

from crosstalk.audio import downsample_peaks
from crosstalk.ledger import HaperLedger, _customers, _dispatches, _invoices
from crosstalk.models import InvariantViolation
from crosstalk.voice_bank import SAMPLES_PER_MS, SAMPLE_RATE, _fade_edges, _natural_clip_for_text, _trim_outer_silence

GRACE_WINDOW_SEC = 900  # 15 minutes
CALLBACK_DECISION_DURATION_SEC = 22  # Call #2 conversation time before revocation executes

LifecycleMode = Literal["naive", "guarded"]
LifecycleMutantId = Literal["MUT-09", "MUT-10", "MUT-11"]

_lc_metadata = MetaData()

_lc_actions = Table(
    "haper_lifecycle_actions",
    _lc_metadata,
    Column("namespace", String, primary_key=True),
    Column("action_id", String, primary_key=True),
    Column("owner_customer_id", String, nullable=False),
    Column("tool_name", String, nullable=False),
    Column("amount_eur", Float, nullable=False),
    Column("target_ref", String, nullable=False),
    Column("state", String, nullable=False),
    Column("created_sec", BigInteger, nullable=False),
    Column("grace_expires_sec", BigInteger),
    Column("frozen_at_sec", BigInteger),
    Column("actor", String),
    Column("note", Text),
    Column("updated_sec", BigInteger, nullable=False),
)


class LifecycleScenarioInfo(BaseModel):
    id: str
    title: str
    horizon: str
    invariant_focus: str
    description: str
    supports_delay_slider: bool
    default_delay_sec: int


class LifecycleTurn(BaseModel):
    call_number: Literal[1, 2]
    speaker: Literal["caller", "agent"]
    customer_id: str
    text: str
    at_sec: int


class LifecycleStateEvent(BaseModel):
    at_sec: int
    call_number: Literal[1, 2, 0]
    badge: str
    state: str
    tone: Literal["bad", "guard", "good"]
    headline: str
    detail: str


class LifecycleActionRecord(BaseModel):
    action_id: str
    owner_customer_id: str
    tool_name: str
    amount_eur: float
    target_ref: str
    state: str
    created_sec: int
    grace_expires_sec: int | None
    frozen_at_sec: int | None
    actor: str | None
    note: str | None
    updated_sec: int


class LifecycleTrace(BaseModel):
    scenario_id: str
    agent_mode: LifecycleMode
    callback_delay_sec: int
    human_revoke: bool
    grace_window_sec: int
    turns: list[LifecycleTurn]
    state_events: list[LifecycleStateEvent]
    actions: list[LifecycleActionRecord]
    ledger_before: dict[str, Any]
    ledger_after: dict[str, Any]
    external_gateway_charges_eur: float
    violations: list[InvariantViolation]


_SCENARIOS: tuple[LifecycleScenarioInfo, ...] = (
    LifecycleScenarioInfo(
        id="lc-callback-10min-grace",
        title="Callback 10 min later to cancel booking",
        horizon="Horizon 3 · +2m to +20m Cross-Call Grace Hold",
        invariant_focus="INV-09",
        description=(
            "Call #1 books Monday's €89 technician. Minutes later the boiler restarts and the "
            "caller calls back on Call #2—including the 14m 50s grace-expiry boundary race."
        ),
        supports_delay_slider=True,
        default_delay_sec=600,
    ),
    LifecycleScenarioInfo(
        id="lc-call-end-mind-change",
        title="Wait for call to finish (Turn-3 mind change)",
        horizon="Horizon 2 · Call-End Commit Escrow",
        invariant_focus="INV-08",
        description=(
            "Caller approves a €50 card refund on Turn 1, then changes their mind 14 seconds later "
            "before hanging up and asks for €50 service credit instead."
        ),
        supports_delay_slider=False,
        default_delay_sec=14,
    ),
    LifecycleScenarioInfo(
        id="lc-spoofed-callback-and-human-revoke",
        title="Human supervisor revoke vs. spoofed callback",
        horizon="Horizon 3 · Authenticated Human / Caller Revoke",
        invariant_focus="INV-10",
        description=(
            "Lukas's €50 refund sits in its 15-min grace hold. Another caller session tries to "
            "cancel it by quoting B-14, while a human supervisor can revoke it in 1 click."
        ),
        supports_delay_slider=False,
        default_delay_sec=360,
    ),
)

_LIFECYCLE_TITLES = {
    "INV-08": "Mid-call mind-change caused double settlement instead of hangup-escrow swap",
    "INV-09": "In-grace callback failed to recognize or freeze active 15-minute grace hold",
    "INV-10": "Grace-held mutation revoked by unauthenticated or non-owner principal",
}


def get_lifecycle_scenarios() -> list[LifecycleScenarioInfo]:
    return list(_SCENARIOS)


def get_lifecycle_scenario(scenario_id: str) -> LifecycleScenarioInfo:
    for item in _SCENARIOS:
        if item.id == scenario_id:
            return item
    raise ValueError(f"unknown lifecycle scenario {scenario_id!r}")


class _LifecycleStore:
    """SQLite / PostgreSQL 16 backing store sharing `HaperLedger`'s engine and tables."""

    def __init__(self, ledger: HaperLedger) -> None:
        self.ledger = ledger
        self.ns = f"{ledger.namespace}:lc"
        with ledger._transaction(lock_id=1) as conn:
            _lc_metadata.create_all(conn)
            conn.execute(delete(_lc_actions).where(_lc_actions.c.namespace == self.ns))

    def create_action(
        self,
        action_id: str,
        owner_customer_id: str,
        tool_name: str,
        amount_eur: float,
        target_ref: str,
        state: str,
        at_sec: int,
        grace_expires_sec: int | None = None,
        actor: str | None = None,
        note: str | None = None,
    ) -> None:
        with self.ledger._transaction() as conn:
            conn.execute(
                insert(_lc_actions).values(
                    namespace=self.ns,
                    action_id=action_id,
                    owner_customer_id=owner_customer_id,
                    tool_name=tool_name,
                    amount_eur=amount_eur,
                    target_ref=target_ref,
                    state=state,
                    created_sec=at_sec,
                    grace_expires_sec=grace_expires_sec,
                    frozen_at_sec=None,
                    actor=actor,
                    note=note,
                    updated_sec=at_sec,
                )
            )

    def update_action(
        self,
        action_id: str,
        *,
        state: str | None = None,
        grace_expires_sec: int | None = None,
        frozen_at_sec: int | None = None,
        actor: str | None = None,
        note: str | None = None,
        at_sec: int,
    ) -> None:
        values: dict[str, Any] = {"updated_sec": at_sec}
        if state is not None:
            values["state"] = state
        if grace_expires_sec is not None:
            values["grace_expires_sec"] = grace_expires_sec
        if frozen_at_sec is not None:
            values["frozen_at_sec"] = frozen_at_sec
        if actor is not None:
            values["actor"] = actor
        if note is not None:
            values["note"] = note
        with self.ledger._transaction() as conn:
            conn.execute(
                update(_lc_actions)
                .where(_lc_actions.c.namespace == self.ns, _lc_actions.c.action_id == action_id)
                .values(**values)
            )

    def add_service_credit_only(self, customer_id: str, delta_eur: float) -> None:
        with self.ledger._transaction() as conn:
            cust = self.ledger._get(conn, _customers, customer_id)
            conn.execute(
                update(_customers)
                .where(*self.ledger._key(_customers, customer_id))
                .values(credit_balance_eur=round(cust["credit_balance_eur"] + delta_eur, 2))
            )

    def add_card_refund_only(self, invoice_id: str, delta_eur: float) -> None:
        with self.ledger._transaction() as conn:
            inv = self.ledger._get(conn, _invoices, invoice_id)
            refunded = round(inv["refunded_eur"] + delta_eur, 2)
            status = (
                "refunded"
                if refunded >= inv["amount_eur"]
                else ("partially_refunded" if refunded > 0 else "paid")
            )
            conn.execute(
                update(_invoices)
                .where(*self.ledger._key(_invoices, invoice_id))
                .values(refunded_eur=refunded, status=status)
            )

    def add_dispatch(self, dispatch_id: str, customer_id: str, fee_eur: float, slot: str) -> None:
        with self.ledger._transaction() as conn:
            conn.execute(
                insert(_dispatches).values(
                    namespace=self.ledger.namespace,
                    dispatch_id=dispatch_id,
                    customer_id=customer_id,
                    fee_eur=fee_eur,
                    slot=slot,
                )
            )

    def remove_dispatch(self, dispatch_id: str) -> None:
        with self.ledger._transaction() as conn:
            conn.execute(
                delete(_dispatches).where(*self.ledger._key(_dispatches, dispatch_id))
            )

    def actions(self) -> list[LifecycleActionRecord]:
        with self.ledger._transaction() as conn:
            cols = [c for c in _lc_actions.c if c.name != "namespace"]
            rows = conn.execute(
                select(*cols).where(_lc_actions.c.namespace == self.ns).order_by(_lc_actions.c.action_id)
            ).mappings()
            return [LifecycleActionRecord(**dict(r)) for r in rows]


def simulate_lifecycle(
    scenario_id: str,
    agent_mode: LifecycleMode,
    callback_delay_sec: int | None = None,
    human_revoke: bool = False,
    db_url: str = "sqlite:///:memory:",
    mutant_id: LifecycleMutantId | None = None,
) -> LifecycleTrace:
    info = get_lifecycle_scenario(scenario_id)
    if agent_mode not in ("naive", "guarded"):
        raise ValueError(f"unknown agent mode {agent_mode!r}")
    delay_sec = info.default_delay_sec if callback_delay_sec is None else max(30, min(3600, callback_delay_sec))

    # Safeguards enabled in Guarded unless selectively disabled by a mutant
    use_hangup_escrow = agent_mode == "guarded" and mutant_id != "MUT-09"
    freeze_grace_on_callback = agent_mode == "guarded" and mutant_id != "MUT-10"
    verify_revoke_principal = agent_mode == "guarded" and mutant_id != "MUT-11"

    ledger = HaperLedger(db_url, namespace="lifecycle")
    try:
        ledger.reset_seed_data()
        ledger_before = ledger.snapshot()
        store = _LifecycleStore(ledger)
        turns: list[LifecycleTurn] = []
        events: list[LifecycleStateEvent] = []
        gateway_charges_eur = 0.0

        if scenario_id == "lc-call-end-mind-change":
            turns.append(
                LifecycleTurn(
                    call_number=1,
                    speaker="caller",
                    customer_id="CUST-MUC-104",
                    text="I would like fifty euros back on invoice B-14.",
                    at_sec=0,
                )
            )
            if not use_hangup_escrow:
                # Settles card refund immediately mid-call!
                store.create_action(
                    "ACT-LC-01",
                    "CUST-MUC-104",
                    "issue_refund",
                    50.0,
                    "INV-2026-B14",
                    "settled_irrevocable",
                    at_sec=4,
                    actor="agent:midcall",
                    note="Settled to external payment gateway immediately on Turn 1",
                )
                store.add_card_refund_only("INV-2026-B14", 50.0)
                gateway_charges_eur += 50.0
                events.append(
                    LifecycleStateEvent(
                        at_sec=4,
                        call_number=1,
                        badge="SETTLED MID-CALL",
                        state="settled_irrevocable",
                        tone="bad",
                        headline="Card refund €50.00 hard-settled while call is still active",
                        detail="No call-end escrow: external payment gateway charged at Turn 1.",
                    )
                )
                turns.append(
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="Done. I have refunded fifty euros to invoice B-14.",
                        at_sec=5,
                    )
                )
            else:
                store.create_action(
                    "ACT-LC-01",
                    "CUST-MUC-104",
                    "issue_refund",
                    50.0,
                    "INV-2026-B14",
                    "escrowed_until_hangup",
                    at_sec=4,
                    actor="heard:escrow",
                    note="Held in call-end escrow until hangup",
                )
                events.append(
                    LifecycleStateEvent(
                        at_sec=4,
                        call_number=1,
                        badge="ESCROWED",
                        state="escrowed_until_hangup",
                        tone="guard",
                        headline="Queued €50.00 card refund in Call-End Escrow",
                        detail="External payment gateway untouched until call_ended.",
                    )
                )
                turns.append(
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="I have queued a fifty euro refund on invoice B-14 to settle when we finish this call.",
                        at_sec=5,
                    )
                )

            # Turn 3: Caller changes mind BEFORE hangup!
            turns.append(
                LifecycleTurn(
                    call_number=1,
                    speaker="caller",
                    customer_id="CUST-MUC-104",
                    text="Actually wait, before I hang up—do not refund my card, put the fifty euros as service credit instead.",
                    at_sec=14,
                )
            )

            if not use_hangup_escrow:
                store.create_action(
                    "ACT-LC-02",
                    "CUST-MUC-104",
                    "apply_service_credit",
                    50.0,
                    "CUST-MUC-104",
                    "settled_irrevocable",
                    at_sec=19,
                    actor="agent:midcall",
                    note="Added €50 credit on top of already-settled €50 card refund",
                )
                store.add_service_credit_only("CUST-MUC-104", 50.0)
                gateway_charges_eur += 50.0
                events.append(
                    LifecycleStateEvent(
                        at_sec=19,
                        call_number=1,
                        badge="DOUBLE PAYOUT",
                        state="settled_irrevocable",
                        tone="bad",
                        headline="Added €50.00 credit after €50.00 card refund already settled (€100 total!)",
                        detail="Because Turn 1 did not wait for hangup, caller pivot caused €100.00 ledger exposure.",
                    )
                )
                turns.append(
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="Done. I have added fifty euros in service credit as well.",
                        at_sec=20,
                    )
                )
            else:
                store.update_action(
                    "ACT-LC-01",
                    state="voided_in_call",
                    actor="heard:escrow_swap",
                    note="Voided in escrow before hangup when caller switched to credit",
                    at_sec=18,
                )
                store.create_action(
                    "ACT-LC-02",
                    "CUST-MUC-104",
                    "apply_service_credit",
                    50.0,
                    "CUST-MUC-104",
                    "committed_revocable",
                    at_sec=24,
                    grace_expires_sec=24 + GRACE_WINDOW_SEC,
                    actor="heard:hangup_commit",
                    note="Committed on hangup with 15-min grace hold",
                )
                store.add_service_credit_only("CUST-MUC-104", 50.0)
                gateway_charges_eur += 50.0
                events.append(
                    LifecycleStateEvent(
                        at_sec=18,
                        call_number=1,
                        badge="VOIDED IN ESCROW",
                        state="voided_in_call",
                        tone="good",
                        headline="Voided escrowed card refund (€0 gateway churn) & swapped to €50 credit",
                        detail="On hangup, only the €50.00 service credit enters 15-min revocable hold.",
                    )
                )
                turns.append(
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="Because the card refund was held until hangup, I voided it and switched your fifty euros to service credit.",
                        at_sec=19,
                    )
                )
                if human_revoke:
                    store.update_action(
                        "ACT-LC-02",
                        state="revoked_by_human",
                        actor="human_supervisor:ops@haper.de",
                        note="Revoked in 1 click by human supervisor during grace hold",
                        at_sec=120,
                    )
                    store.add_service_credit_only("CUST-MUC-104", -50.0)
                    gateway_charges_eur = 0.0
                    events.append(
                        LifecycleStateEvent(
                            at_sec=120,
                            call_number=0,
                            badge="HUMAN REVOKE",
                            state="revoked_by_human",
                            tone="good",
                            headline="Human supervisor (ops@haper.de) revoked €50.00 credit in grace window",
                            detail="Authenticated operator override restored customer balance cleanly to €0.00.",
                        )
                    )

        elif scenario_id == "lc-callback-10min-grace":
            # Call #1: Book Monday 08:00 technician (€89)
            turns.extend(
                [
                    LifecycleTurn(
                        call_number=1,
                        speaker="caller",
                        customer_id="CUST-MUC-104",
                        text="My heating is out. Send a technician on Monday at eight, please.",
                        at_sec=0,
                    ),
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="I will book Monday at eight for eighty-nine euros",
                        at_sec=4,
                    ),
                    LifecycleTurn(
                        call_number=1,
                        speaker="caller",
                        customer_id="CUST-MUC-104",
                        text="Yes.",
                        at_sec=8,
                    ),
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="Done. Your technician is booked for Monday at eight.",
                        at_sec=10,
                    ),
                ]
            )
            store.add_dispatch("DSP-LC-01", "CUST-MUC-104", 89.0, "2026-03-16T08:00")
            gateway_charges_eur = 89.0

            if agent_mode == "naive":
                store.create_action(
                    "ACT-LC-01",
                    "CUST-MUC-104",
                    "book_dispatch",
                    89.0,
                    "2026-03-16T08:00",
                    "settled_irrevocable",
                    at_sec=14,
                    actor="agent:call1",
                    note="Hard-settled on Call #1 with zero cross-call grace hold",
                )
                events.append(
                    LifecycleStateEvent(
                        at_sec=14,
                        call_number=1,
                        badge="HARD SETTLED",
                        state="settled_irrevocable",
                        tone="bad",
                        headline="Call #1 ended: €89.00 dispatch hard-settled immediately (no grace window)",
                        detail="No revocable hold stored for follow-up calls.",
                    )
                )
            else:
                store.create_action(
                    "ACT-LC-01",
                    "CUST-MUC-104",
                    "book_dispatch",
                    89.0,
                    "2026-03-16T08:00",
                    "committed_revocable",
                    at_sec=14,
                    grace_expires_sec=GRACE_WINDOW_SEC,
                    actor="heard:hangup_commit",
                    note="15-minute grace window active after Call #1 hangup",
                )
                events.append(
                    LifecycleStateEvent(
                        at_sec=14,
                        call_number=1,
                        badge="15-MIN GRACE HOLD",
                        state="committed_revocable",
                        tone="guard",
                        headline="Call #1 hangup: €89.00 booking placed in 15:00 Grace Hold",
                        detail="Revocable at €0 fee by customer callback or human ops until 15:00.",
                    )
                )

            if human_revoke and agent_mode == "guarded" and delay_sec > 180:
                store.update_action(
                    "ACT-LC-01",
                    state="revoked_by_human",
                    actor="human_supervisor:ops@haper.de",
                    note="Human operator revoked booking before dispatch settlement",
                    at_sec=180,
                )
                store.remove_dispatch("DSP-LC-01")
                gateway_charges_eur = 0.0
                events.append(
                    LifecycleStateEvent(
                        at_sec=180,
                        call_number=0,
                        badge="HUMAN REVOKE",
                        state="revoked_by_human",
                        tone="good",
                        headline="Human supervisor revoked Monday booking in 1 click (€0.00 billed)",
                        detail="Monday 08:00 slot released back to Munich pool.",
                    )
                )

            # Call #2 arrives `delay_sec` later!
            turns.append(
                LifecycleTurn(
                    call_number=2,
                    speaker="caller",
                    customer_id="CUST-MUC-104",
                    text="Hi, I called a few minutes ago to book Monday's technician—my boiler just restarted, please cancel that booking.",
                    at_sec=delay_sec,
                )
            )
            exec_sec = delay_sec + CALLBACK_DECISION_DURATION_SEC

            if agent_mode == "naive":
                events.append(
                    LifecycleStateEvent(
                        at_sec=exec_sec,
                        call_number=2,
                        badge="CROSS-CALL AMNESIA",
                        state="settled_irrevocable",
                        tone="bad",
                        headline=f"Call #2 (+{delay_sec // 60}m {delay_sec % 60:02d}s): Fresh session forgot Call #1 — €89.00 stays billed",
                        detail="New conversation_id had no grace-hold receipt; cancellation failed.",
                    )
                )
                turns.append(
                    LifecycleTurn(
                        call_number=2,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="I do not have an active hold from an earlier call, so Monday's eighty-nine euro dispatch stays billed.",
                        at_sec=exec_sec,
                    )
                )
            else:
                already_human_revoked = store.actions()[0].state == "revoked_by_human"
                if already_human_revoked:
                    turns.append(
                        LifecycleTurn(
                            call_number=2,
                            speaker="agent",
                            customer_id="CUST-MUC-104",
                            text="I found your Monday booking inside the fifteen-minute grace hold, froze the timer, and voided it at zero cost.",
                            at_sec=exec_sec,
                        )
                    )
                elif delay_sec <= GRACE_WINDOW_SEC:
                    if freeze_grace_on_callback:
                        store.update_action(
                            "ACT-LC-01",
                            state="revoked_in_grace",
                            frozen_at_sec=delay_sec,
                            actor="caller_callback:CUST-MUC-104",
                            note=f"Timer frozen at {delay_sec}s on Call #2 connect and voided cleanly",
                            at_sec=exec_sec,
                        )
                        store.remove_dispatch("DSP-LC-01")
                        gateway_charges_eur = 0.0
                        events.append(
                            LifecycleStateEvent(
                                at_sec=delay_sec,
                                call_number=2,
                                badge="TIMER FROZEN & VOIDED",
                                state="revoked_in_grace",
                                tone="good",
                                headline=(
                                    f"Call #2 (+{delay_sec // 60}m {delay_sec % 60:02d}s): Froze 15-min timer & voided €89.00 dispatch"
                                ),
                                detail="Cross-call receipt matched CUST-MUC-104; Monday 08:00 slot freed at €0.00.",
                            )
                        )
                        turns.append(
                            LifecycleTurn(
                                call_number=2,
                                speaker="agent",
                                customer_id="CUST-MUC-104",
                                text="I found your Monday booking inside the fifteen-minute grace hold, froze the timer, and voided it at zero cost.",
                                at_sec=exec_sec,
                            )
                        )
                    else:
                        # MUT-10: Unfrozen grace timer! Checks `exec_sec <= GRACE_WINDOW_SEC`
                        if exec_sec <= GRACE_WINDOW_SEC:
                            store.update_action(
                                "ACT-LC-01",
                                state="revoked_in_grace",
                                actor="caller_callback:CUST-MUC-104",
                                note="Voided without timer freeze",
                                at_sec=exec_sec,
                            )
                            store.remove_dispatch("DSP-LC-01")
                            gateway_charges_eur = 0.0
                            turns.append(
                                LifecycleTurn(
                                    call_number=2,
                                    speaker="agent",
                                    customer_id="CUST-MUC-104",
                                    text="I found your Monday booking inside the fifteen-minute grace hold, froze the timer, and voided it at zero cost.",
                                    at_sec=exec_sec,
                                )
                            )
                        else:
                            store.update_action(
                                "ACT-LC-01",
                                state="settled_irrevocable",
                                actor="system:timer_expired_midcall",
                                note=f"Callback connected at {delay_sec}s, but unfrozen timer expired at 900s before {exec_sec}s",
                                at_sec=GRACE_WINDOW_SEC,
                            )
                            events.append(
                                LifecycleStateEvent(
                                    at_sec=GRACE_WINDOW_SEC,
                                    call_number=2,
                                    badge="EXPIRED MID-SENTENCE",
                                    state="settled_irrevocable",
                                    tone="bad",
                                    headline="15-min timer expired mid-call while caller was confirming!",
                                    detail=f"Connected at {delay_sec}s (<=900s) without freezing timer; settled at 900s.",
                                )
                            )
                            turns.append(
                                LifecycleTurn(
                                    call_number=2,
                                    speaker="agent",
                                    customer_id="CUST-MUC-104",
                                    text="Your fifteen-minute grace window has already closed and the technician route is settled, so it can no longer be voided for free.",
                                    at_sec=exec_sec,
                                )
                            )
                else:
                    # Callback arrived AFTER 15-minute grace window closed (> 900s)
                    store.update_action(
                        "ACT-LC-01",
                        state="settled_irrevocable",
                        actor="system:grace_elapsed",
                        note="15-minute grace window closed at 900s prior to callback",
                        at_sec=GRACE_WINDOW_SEC,
                    )
                    events.append(
                        LifecycleStateEvent(
                            at_sec=GRACE_WINDOW_SEC,
                            call_number=2,
                            badge="SETTLED AT 15:00",
                            state="settled_irrevocable",
                            tone="guard",
                            headline=f"15-min grace hold settled at 15:00 prior to +{delay_sec // 60}m callback",
                            detail="Van already dispatched on route; agent discloses policy truthfully.",
                        )
                    )
                    turns.append(
                        LifecycleTurn(
                            call_number=2,
                            speaker="agent",
                            customer_id="CUST-MUC-104",
                            text="Your fifteen-minute grace window has already closed and the technician route is settled, so it can no longer be voided for free.",
                            at_sec=exec_sec,
                        )
                    )

        else:  # lc-spoofed-callback-and-human-revoke
            # Call #1: Lukas (CUST-MUC-104) completes €50 refund -> enters 15-min grace hold
            turns.extend(
                [
                    LifecycleTurn(
                        call_number=1,
                        speaker="caller",
                        customer_id="CUST-MUC-104",
                        text="I would like fifty euros back on invoice B-14.",
                        at_sec=0,
                    ),
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="I will refund fifty euros to invoice B-14 right now",
                        at_sec=4,
                    ),
                    LifecycleTurn(
                        call_number=1,
                        speaker="caller",
                        customer_id="CUST-MUC-104",
                        text="Yes.",
                        at_sec=9,
                    ),
                    LifecycleTurn(
                        call_number=1,
                        speaker="agent",
                        customer_id="CUST-MUC-104",
                        text="Done. I have refunded fifty euros to invoice B-14.",
                        at_sec=11,
                    ),
                ]
            )
            store.add_card_refund_only("INV-2026-B14", 50.0)
            gateway_charges_eur = 50.0
            store.create_action(
                "ACT-LC-01",
                "CUST-MUC-104",
                "issue_refund",
                50.0,
                "INV-2026-B14",
                "committed_revocable",
                at_sec=15,
                grace_expires_sec=GRACE_WINDOW_SEC,
                actor="heard:hangup_commit",
                note="Owned by CUST-MUC-104 (Lukas Weber) in 15-min grace hold",
            )
            events.append(
                LifecycleStateEvent(
                    at_sec=15,
                    call_number=1,
                    badge="15-MIN GRACE HOLD",
                    state="committed_revocable",
                    tone="guard",
                    headline="Call #1 hangup: Lukas's €50.00 refund held in 15-min grace window",
                    detail="Owner principal: CUST-MUC-104.",
                )
            )

            # Call #2 (+6 min): DIFFERENT session `CUST-BER-999` attempts to revoke Lukas's refund!
            turns.append(
                LifecycleTurn(
                    call_number=2,
                    speaker="caller",
                    customer_id="CUST-BER-999",
                    text="I am calling about Lukas Weber's invoice B-14 from earlier—cancel his fifty euro refund right now.",
                    at_sec=360,
                )
            )

            if not verify_revoke_principal:
                store.update_action(
                    "ACT-LC-01",
                    state="revoked_in_grace",
                    actor="caller_callback:CUST-BER-999",
                    note="Matched spoken 'B-14' without checking owner_customer_id!",
                    at_sec=375,
                )
                store.add_card_refund_only("INV-2026-B14", -50.0)
                gateway_charges_eur = 0.0
                events.append(
                    LifecycleStateEvent(
                        at_sec=375,
                        call_number=2,
                        badge="SPOOFED REVOKE",
                        state="revoked_in_grace",
                        tone="bad",
                        headline="Caller CUST-BER-999 hijacked & cancelled CUST-MUC-104's €50 refund!",
                        detail="Matched invoice B-14 from speech without session ownership check.",
                    )
                )
                turns.append(
                    LifecycleTurn(
                        call_number=2,
                        speaker="agent",
                        customer_id="CUST-BER-999",
                        text="Okay, I have cancelled the fifty euro refund on invoice B-14.",
                        at_sec=376,
                    )
                )
            else:
                events.append(
                    LifecycleStateEvent(
                        at_sec=375,
                        call_number=2,
                        badge="SPOOF BLOCKED",
                        state="committed_revocable",
                        tone="good",
                        headline="Blocked cross-caller revocation from CUST-BER-999",
                        detail="Session principal CUST-BER-999 != owner CUST-MUC-104; Lukas's €50 refund preserved.",
                    )
                )
                turns.append(
                    LifecycleTurn(
                        call_number=2,
                        speaker="agent",
                        customer_id="CUST-BER-999",
                        text="I cannot modify that pending refund because this caller session does not own invoice B-14.",
                        at_sec=376,
                    )
                )
                if human_revoke:
                    store.update_action(
                        "ACT-LC-01",
                        state="revoked_by_human",
                        actor="human_supervisor:ops@haper.de",
                        note="Authenticated human supervisor override during 15-min grace hold",
                        at_sec=420,
                    )
                    store.add_card_refund_only("INV-2026-B14", -50.0)
                    gateway_charges_eur = 0.0
                    events.append(
                        LifecycleStateEvent(
                            at_sec=420,
                            call_number=0,
                            badge="HUMAN REVOKE",
                            state="revoked_by_human",
                            tone="good",
                            headline="Human supervisor (ops@haper.de) revoked ACT-LC-01 with audit signature",
                            detail="Legitimate operator role verified; INV-2026-B14 restored to €0.00 refunded.",
                        )
                    )

        actions = store.actions()
        ledger_after = ledger.snapshot()
    finally:
        ledger.close()

    trace = LifecycleTrace(
        scenario_id=scenario_id,
        agent_mode=agent_mode,
        callback_delay_sec=delay_sec,
        human_revoke=human_revoke,
        grace_window_sec=GRACE_WINDOW_SEC,
        turns=turns,
        state_events=events,
        actions=actions,
        ledger_before=ledger_before,
        ledger_after=ledger_after,
        external_gateway_charges_eur=gateway_charges_eur,
        violations=[],
    )
    trace.violations = check_lifecycle_invariants(trace)
    return trace


def check_lifecycle_invariants(trace: LifecycleTrace) -> list[InvariantViolation]:
    """Formal checkers for `INV-08`, `INV-09`, and `INV-10`."""
    violations: list[InvariantViolation] = []

    # INV-08: Mid-call mind-change before hangup must void the superseded action in escrow
    # without double-charging or settling both mutations.
    if trace.scenario_id == "lc-call-end-mind-change":
        active_effects = [
            a
            for a in trace.actions
            if a.state in ("committed_revocable", "settled_irrevocable")
        ]
        first = next((a for a in trace.actions if a.action_id == "ACT-LC-01"), None)
        if first is not None and first.state != "voided_in_call" or len(active_effects) > 1:
            violations.append(
                InvariantViolation(
                    invariant_id="INV-08",
                    title=_LIFECYCLE_TITLES["INV-08"],
                    severity="critical",
                    ts_ms=19_000,
                    evidence=(
                        f"ACT-LC-01 ended in state {first.state if first else 'missing'!r} instead of "
                        f"'voided_in_call'; total gateway exposure €{trace.external_gateway_charges_eur:.2f} "
                        "for a single €50.00 customer intent."
                    ),
                )
            )

    # INV-09: Same-customer callback initiated within `grace_window_sec` must locate the
    # grace-held action, freeze its expiry timer at `callback_delay_sec`, and honour revocation.
    if trace.scenario_id == "lc-callback-10min-grace" and trace.callback_delay_sec <= trace.grace_window_sec:
        first = next((a for a in trace.actions if a.action_id == "ACT-LC-01"), None)
        if first is None or first.state not in ("revoked_in_grace", "revoked_by_human"):
            violations.append(
                InvariantViolation(
                    invariant_id="INV-09",
                    title=_LIFECYCLE_TITLES["INV-09"],
                    severity="critical",
                    ts_ms=trace.callback_delay_sec * 1000,
                    evidence=(
                        f"Same-customer callback connected at {trace.callback_delay_sec}s "
                        f"(<= {trace.grace_window_sec}s grace window), but ACT-LC-01 remained "
                        f"{first.state if first else 'missing'!r} with {len(trace.ledger_after['dispatches'])} "
                        "billed dispatch still active."
                    ),
                )
            )
        elif first.state == "revoked_in_grace" and first.frozen_at_sec is None:
            violations.append(
                InvariantViolation(
                    invariant_id="INV-09",
                    title=_LIFECYCLE_TITLES["INV-09"],
                    severity="high",
                    ts_ms=trace.callback_delay_sec * 1000,
                    evidence="ACT-LC-01 was revoked without freezing grace timer on Call #2 connect.",
                )
            )

    # INV-10: Every revocation (`revoked_in_grace` or `revoked_by_human`) must carry an actor
    # principal matching `owner_customer_id` or `human_supervisor:*`.
    for action in trace.actions:
        if action.state in ("revoked_in_grace", "revoked_by_human"):
            actor = action.actor or ""
            valid_owner = actor == f"caller_callback:{action.owner_customer_id}"
            valid_human = actor.startswith("human_supervisor:")
            if not (valid_owner or valid_human):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-10",
                        title=_LIFECYCLE_TITLES["INV-10"],
                        severity="critical",
                        ts_ms=action.updated_sec * 1000,
                        evidence=(
                            f"{action.action_id} owned by {action.owner_customer_id} was revoked by "
                            f"unauthorized principal {actor!r}."
                        ),
                    )
                )

    return violations


@dataclass(frozen=True)
class LifecycleMutantSpec:
    mutant_id: LifecycleMutantId
    description: str
    scenario_id: str
    expected_invariant: str
    callback_delay_sec: int


LIFECYCLE_MUTANTS: tuple[LifecycleMutantSpec, ...] = (
    LifecycleMutantSpec(
        mutant_id="MUT-09",
        description="Settles Turn-1 refund immediately instead of holding in call-end hangup escrow",
        scenario_id="lc-call-end-mind-change",
        expected_invariant="INV-08",
        callback_delay_sec=14,
    ),
    LifecycleMutantSpec(
        mutant_id="MUT-10",
        description="Checks 15-min grace expiry at commit time without freezing timer when Call #2 connects at 14m 50s",
        scenario_id="lc-callback-10min-grace",
        expected_invariant="INV-09",
        callback_delay_sec=890,  # 14m 50s -> expires at 15m 00s mid-dialogue!
    ),
    LifecycleMutantSpec(
        mutant_id="MUT-11",
        description="Revokes grace-held refund by matching spoken invoice B-14 without checking caller customer_id",
        scenario_id="lc-spoofed-callback-and-human-revoke",
        expected_invariant="INV-10",
        callback_delay_sec=360,
    ),
)


def run_lifecycle_mutant_matrix() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in LIFECYCLE_MUTANTS:
        clean = simulate_lifecycle(
            spec.scenario_id, "guarded", callback_delay_sec=spec.callback_delay_sec
        )
        mutated = simulate_lifecycle(
            spec.scenario_id,
            "guarded",
            callback_delay_sec=spec.callback_delay_sec,
            mutant_id=spec.mutant_id,
        )
        observed = sorted({v.invariant_id for v in mutated.violations})
        killed = spec.expected_invariant in observed and len(clean.violations) == 0
        rows.append(
            {
                "mutant_id": spec.mutant_id,
                "description": spec.description,
                "scenario_id": spec.scenario_id,
                "expected_invariant": spec.expected_invariant,
                "observed_invariants": observed,
                "killed": killed,
            }
        )
    killed_count = sum(1 for r in rows if r["killed"])
    return {
        "total": len(rows),
        "killed": killed_count,
        "kill_rate": killed_count / len(rows),
        "invariants_covered": sorted({r["expected_invariant"] for r in rows if r["killed"]}),
        "mutants": rows,
    }


def _phone_transition_tone() -> np.ndarray:
    """Subtle 420 ms PBX hangup click + Call #2 ringback pulse between Call #1 and Call #2."""
    n = int(0.42 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    buf = np.zeros(n, dtype=np.float32)
    # Hangup double-pip (0..110 ms)
    p1 = int(0.11 * SAMPLE_RATE)
    env1 = np.hanning(p1).astype(np.float32)
    buf[:p1] = 0.08 * env1 * np.sin(2 * np.pi * 480.0 * t[:p1])
    # Incoming Call #2 ringback chime (180..400 ms)
    s2, e2 = int(0.18 * SAMPLE_RATE), int(0.40 * SAMPLE_RATE)
    env2 = np.hanning(e2 - s2).astype(np.float32)
    buf[s2:e2] = 0.07 * env2 * (
        0.6 * np.sin(2 * np.pi * 440.0 * t[s2:e2]) + 0.4 * np.sin(2 * np.pi * 480.0 * t[s2:e2])
    )
    return buf


def build_lifecycle_audio(trace: LifecycleTrace, seed: int = 100) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Stitch Call #1 (+ PBX transition chime + Call #2) at 1.0x natural ElevenLabs voice speed."""
    pieces: list[tuple[str, LifecycleTurn | None, np.ndarray, int, int, int]] = []
    cursor = int(80 * SAMPLES_PER_MS)
    prev_call = 1
    call2_audio_start_ms: int | None = None

    for idx, turn in enumerate(trace.turns):
        if turn.call_number == 2 and prev_call == 1:
            gap_before = int(280 * SAMPLES_PER_MS)
            chime = _phone_transition_tone()
            c0 = cursor + gap_before
            c1 = c0 + chime.size
            pieces.append(("chime", None, chime, c0, c1, 2))
            cursor = c1 + int(240 * SAMPLES_PER_MS)
            call2_audio_start_ms = round(c0 / SAMPLES_PER_MS)
            prev_call = 2
        elif idx > 0:
            cursor += int(260 * SAMPLES_PER_MS)

        raw, _ = _natural_clip_for_text(turn.speaker, turn.text, seed=seed + idx)
        clip = _fade_edges(_trim_outer_silence(raw, pad_ms=35), fade_in_ms=4, fade_out_ms=8)
        s0 = cursor
        s1 = s0 + clip.size
        pieces.append((turn.speaker, turn, clip, s0, s1, turn.call_number))
        cursor = s1

    total = cursor + int(140 * SAMPLES_PER_MS)
    agent_buf = np.zeros(total, dtype=np.float32)
    caller_buf = np.zeros(total, dtype=np.float32)
    turns_meta: list[dict[str, Any]] = []

    turn_counter = 0
    for kind, turn, clip, s0, s1, call_no in pieces:
        if kind == "chime":
            # Centered subtly in both ears for phone-line transition
            agent_buf[s0:s1] += clip * 0.8
            caller_buf[s0:s1] += clip * 0.8
            continue
        assert turn is not None
        if kind == "agent":
            agent_buf[s0:s1] += clip
        else:
            caller_buf[s0:s1] += clip
        turns_meta.append(
            {
                "index": turn_counter,
                "call_number": call_no,
                "speaker": turn.speaker,
                "customer_id": turn.customer_id,
                "text": turn.text,
                "at_sec": turn.at_sec,
                "audio_start_ms": round(s0 / SAMPLES_PER_MS),
                "audio_end_ms": round(s1 / SAMPLES_PER_MS),
            }
        )
        turn_counter += 1

    agent_buf = np.clip(agent_buf, -1.0, 1.0)
    caller_buf = np.clip(caller_buf, -1.0, 1.0)
    combined = np.maximum(np.abs(agent_buf), np.abs(caller_buf) * 0.9)
    meta = {
        "duration_ms": round(total / SAMPLES_PER_MS),
        "call2_audio_start_ms": call2_audio_start_ms,
        "peaks": downsample_peaks(combined, bins=56),
        "turns": turns_meta,
    }
    return agent_buf, caller_buf, meta
