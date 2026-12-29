import json
import re
import time
import types
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import pytest
from pydantic import ValidationError

from crosstalk.models import (
    CallTrace,
    DoneAction,
    HeardSegment,
    InvariantViolation,
    ProtocolEvent,
    SaidSegment,
    WaveformPeaks,
    WordSpan,
)
from crosstalk.scheduler import DeterministicScheduler, PlayoutClock

TRACE_TS = Path(__file__).resolve().parents[2] / "frontend" / "src" / "types" / "trace.ts"


def make_said(**overrides: Any) -> SaidSegment:
    fields: dict[str, Any] = {
        "turn_id": "t1",
        "text": "refund fifty euros now",
        "words": [
            WordSpan(text="refund", start_ms=1000, end_ms=1300),
            WordSpan(text="fifty", start_ms=1350, end_ms=1600, critical=True),
            WordSpan(text="euros", start_ms=1650, end_ms=1900, critical=True),
            WordSpan(text="now", start_ms=1950, end_ms=2200),
        ],
        "start_ms": 1000,
        "end_ms": 2200,
    }
    return SaidSegment(**(fields | overrides))


def make_trace(**overrides: Any) -> CallTrace:
    said = make_said()
    fields: dict[str, Any] = {
        "seed": 7,
        "scenario_id": "s",
        "agent_mode": "naive",
        "barge_in_offset_ms": 500,
        "tool_latency_ms": 450,
        "channel_profile": "clean",
        "clock_mode": "virtual_configured",
        "said": [said],
        "heard": [PlayoutClock.compute_heard(said, 1500)],
        "done": [
            DoneAction(
                action_id="a1",
                tool_name="issue_refund",
                idempotency_key=None,
                args={"amount_eur": 50.0},
                status="committed",
                requested_ms=100,
                completed_ms=550,
            )
        ],
        "events": [
            ProtocolEvent(seq=0, ts_ms=0, direction="internal", event_type="x", payload={"n": [1]})
        ],
        "violations": [
            InvariantViolation(
                invariant_id="INV-01", title="t", severity="critical", ts_ms=550, evidence="e"
            )
        ],
        "ledger_before": {"refunded": 0.0},
        "ledger_after": {"refunded": 50.0},
    }
    return CallTrace(**(fields | overrides))


# --- models ---------------------------------------------------------------


def test_call_trace_survives_json_round_trip() -> None:
    trace = make_trace(
        waveform=WaveformPeaks(said_peaks=[0.1], heard_peaks=[0.2], caller_peaks=[], duration_ms=9)
    )
    assert CallTrace.model_validate_json(trace.model_dump_json()) == trace


def test_model_defaults() -> None:
    trace = make_trace()
    assert trace.waveform is None
    assert trace.done[0].committed_before_consent is False
    assert trace.said[0].sample_rate == 16000
    assert trace.said[0].words[0].critical is False


def test_idempotency_key_is_nullable_but_must_be_stated() -> None:
    fields = make_trace().done[0].model_dump()
    del fields["idempotency_key"]
    with pytest.raises(ValidationError):
        DoneAction(**fields)


@pytest.mark.parametrize("field", ["agent_mode", "clock_mode"])
def test_call_trace_rejects_unknown_modes(field: str) -> None:
    with pytest.raises(ValidationError):
        make_trace(**{field: "bogus"})


# --- PlayoutClock ---------------------------------------------------------


@pytest.mark.parametrize(
    ("barge_in_ms", "cut", "heard", "truncated", "interrupted", "critical_heard"),
    [
        pytest.param(None, 2200, "refund fifty euros now", "", False, True, id="no-barge-in"),
        pytest.param(1700, 1700, "refund fifty", "euros now", True, False, id="mid-critical-word"),
        pytest.param(1899, 1899, "refund fifty", "euros now", True, False, id="1ms-short"),
        pytest.param(1900, 1900, "refund fifty euros", "now", True, True, id="on-word-end"),
        pytest.param(400, 1000, "", "refund fifty euros now", True, False, id="before-start"),
        pytest.param(2200, 2200, "refund fifty euros now", "", False, True, id="at-end"),
        pytest.param(9000, 2200, "refund fifty euros now", "", False, True, id="after-end"),
    ],
)
def test_compute_heard_splits_at_the_cut(
    barge_in_ms: int | None,
    cut: int,
    heard: str,
    truncated: str,
    interrupted: bool,
    critical_heard: bool,
) -> None:
    assert PlayoutClock.compute_heard(make_said(), barge_in_ms) == HeardSegment(
        turn_id="t1",
        heard_text=heard,
        truncated_text=truncated,
        start_ms=1000,
        played_end_ms=cut,
        samples_sent=19200,
        samples_heard=(cut - 1000) * 16,
        interrupted=interrupted,
        critical_words_heard=critical_heard,
    )


def test_compute_heard_rounds_samples_for_fractional_rates() -> None:
    result = PlayoutClock.compute_heard(make_said(sample_rate=11025), 1333)
    assert result.samples_sent == 13230
    assert result.samples_heard == 3671  # 333 ms * 11.025 = 3671.325


def test_no_critical_words_means_nothing_critical_was_missed() -> None:
    said = make_said(words=[WordSpan(text="hello", start_ms=1000, end_ms=2200)])
    assert PlayoutClock.compute_heard(said, 1100).critical_words_heard is True


# --- DeterministicScheduler -----------------------------------------------


def test_events_fire_by_time_then_insertion_order() -> None:
    sched = DeterministicScheduler(seed=1)
    fired: list[tuple[int, str]] = []
    for ts, kind in [(50, "late"), (10, "b"), (10, "a"), (0, "first")]:
        sched.schedule_at(ts, kind, {}, lambda ev: fired.append((sched.now_ms, ev.kind)))
    sched.run_until_idle()
    assert fired == [(0, "first"), (10, "b"), (10, "a"), (50, "late")]
    assert sched.now_ms == 50


def test_handlers_can_schedule_relative_to_virtual_now() -> None:
    sched = DeterministicScheduler(seed=1)
    fired: list[tuple[int, int]] = []

    def tick(ev: Any) -> None:
        fired.append((sched.now_ms, ev.payload["n"]))
        if ev.payload["n"] < 3:
            sched.schedule_after(20, "tick", {"n": ev.payload["n"] + 1}, tick)

    sched.schedule_at(100, "tick", {"n": 1}, tick)
    sched.run_until_idle()
    assert fired == [(100, 1), (120, 2), (140, 3)]


def test_scheduling_in_the_past_is_rejected() -> None:
    sched = DeterministicScheduler(seed=1)
    sched.schedule_at(100, "x", {})
    sched.run_until_idle()
    with pytest.raises(ValueError):
        sched.schedule_at(99, "x", {})
    with pytest.raises(ValueError):
        sched.schedule_after(-1, "x", {})


def test_event_log_keeps_the_payload_as_it_was_when_fired() -> None:
    sched = DeterministicScheduler(seed=1)
    sched.schedule_at(5, "x", {"items": [1]}, lambda ev: ev.payload["items"].append(2))
    sched.run_until_idle()
    assert json.loads(sched.event_log_json()) == [
        {"seq": 0, "ts_ms": 5, "kind": "x", "payload": {"items": [1]}}
    ]


def jittered_log(seed: int) -> str:
    sched = DeterministicScheduler(seed)

    def hop(ev: Any) -> None:
        if ev.payload["left"]:
            delay = sched.rng.randint(0, 5)
            payload = {"noise": sched.rng.random(), "left": ev.payload["left"] - 1}
            sched.schedule_after(delay, "hop", payload, hop)

    for _ in range(3):
        sched.schedule_at(0, "hop", {"left": 40}, hop)
    sched.run_until_idle()
    return sched.event_log_json()


def test_same_seed_is_byte_identical_and_seed_matters() -> None:
    assert jittered_log(42).encode() == jittered_log(42).encode()
    assert jittered_log(42) != jittered_log(43)


def test_hours_of_virtual_time_never_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_sleep(_: float) -> None:
        raise AssertionError("wall-clock sleep")

    monkeypatch.setattr(time, "sleep", no_sleep)
    sched = DeterministicScheduler(seed=1)
    sched.schedule_after(6 * 3_600_000, "x", {})
    sched.run_until_idle()
    assert sched.now_ms == 6 * 3_600_000


# --- TypeScript mirror ----------------------------------------------------

MIRRORED = (
    WordSpan,
    SaidSegment,
    HeardSegment,
    DoneAction,
    ProtocolEvent,
    InvariantViolation,
    WaveformPeaks,
    CallTrace,
)


def ts_type(annotation: Any) -> str:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        return " | ".join(f'"{a}"' for a in args)
    if origin in (Union, types.UnionType):
        return " | ".join(ts_type(a) for a in args)
    if origin is list:
        return f"{ts_type(args[0])}[]"
    if origin is dict:
        return "Record<string, unknown>"
    primitives = {str: "string", int: "number", float: "number", bool: "boolean"}
    primitives[type(None)] = "null"
    return primitives.get(annotation) or annotation.__name__


def test_typescript_interfaces_mirror_the_models() -> None:
    interfaces = {
        name: dict(re.findall(r"^\s*(\w+\??):\s*(.+?);", body, re.M))
        for name, body in re.findall(
            r"export interface (\w+) \{(.*?)\n\}", TRACE_TS.read_text(encoding="utf-8"), re.S
        )
    }
    expected = {
        model.__name__: {f: ts_type(info.annotation) for f, info in model.model_fields.items()}
        for model in MIRRORED
    }
    assert {name: interfaces.get(name) for name in expected} == expected
