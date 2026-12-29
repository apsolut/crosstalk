"""Canonical trace schema. Mirrored by frontend/src/types/trace.ts.

Every `*_ms` field is an absolute position on the call's virtual clock.
"""

from typing import Any, Literal

from pydantic import BaseModel


class WordSpan(BaseModel):
    text: str
    start_ms: int
    end_ms: int
    critical: bool = False


class SaidSegment(BaseModel):
    turn_id: str
    text: str
    words: list[WordSpan]
    start_ms: int
    end_ms: int
    sample_rate: int = 16000


class HeardSegment(BaseModel):
    turn_id: str
    heard_text: str
    truncated_text: str
    start_ms: int
    played_end_ms: int
    samples_sent: int
    samples_heard: int
    interrupted: bool
    critical_words_heard: bool


class DoneAction(BaseModel):
    action_id: str
    tool_name: str
    idempotency_key: str | None
    args: dict[str, Any]
    status: Literal["prepared", "committed", "aborted", "compensated", "rejected"]
    requested_ms: int
    completed_ms: int
    committed_before_consent: bool = False


class ProtocolEvent(BaseModel):
    seq: int
    ts_ms: int
    direction: Literal["inbound", "outbound", "internal"]
    event_type: str
    payload: dict[str, Any]


class InvariantViolation(BaseModel):
    invariant_id: str
    title: str
    severity: Literal["critical", "high"]
    ts_ms: int
    evidence: str


class WaveformPeaks(BaseModel):
    said_peaks: list[float]
    heard_peaks: list[float]
    caller_peaks: list[float]
    duration_ms: int


class CallTrace(BaseModel):
    seed: int
    scenario_id: str
    agent_mode: Literal["naive", "guarded"]
    barge_in_offset_ms: int
    tool_latency_ms: int
    channel_profile: str
    clock_mode: Literal["virtual_configured", "live_measured"]
    said: list[SaidSegment]
    heard: list[HeardSegment]
    done: list[DoneAction]
    events: list[ProtocolEvent]
    violations: list[InvariantViolation]
    ledger_before: dict[str, Any]
    ledger_after: dict[str, Any]
    waveform: WaveformPeaks | None = None
