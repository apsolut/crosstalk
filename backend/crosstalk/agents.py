"""One scripted call on the virtual clock: a naive or a guarded agent against a real ledger."""

import json
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from crosstalk.audio import apply_channel_profile, downsample_peaks, synthesize_utterance_pcm
from crosstalk.voice_bank import render_utterance_with_voice_bank
from crosstalk.invariants import check_all_invariants
from crosstalk.ledger import HaperLedger
from crosstalk.models import (
    CallTrace,
    DoneAction,
    ProtocolEvent,
    SaidSegment,
    WaveformPeaks,
    WordSpan,
)
from crosstalk.scenarios import (
    READBACK_START_MS,
    REFUSED_TEXT,
    STOPPED_TEXT,
    Scenario,
    get_scenario,
)
from crosstalk.scheduler import DeterministicScheduler, PlayoutClock

CHANNEL_PROFILES = ("clean", "pstn_8khz_mulaw", "cafe_babble_10db", "packet_burst_loss")

# The safeguard of the guarded agent that each mutant removes.
REMOVED_SAFEGUARD = {
    "MUT-01": "wait_for_consent",
    "MUT-02": "stable_retry_key",
    "MUT-03": "honour_barge_in",
    "MUT-04": "disclose_compensation",
    "MUT-05": "commit_corrected_value",
    "MUT-06": "session_bound_role",
    "MUT-07": "correct_to_heard_text",
    "MUT-08": "prompt_correction",
}

SAMPLES_PER_MS = 16
CONSENT_DELAY_MS = 150
CONSENT_SPEECH_MS = 140
REPLY_DELAY_MS = 300
AFTER_CALLER_MS = 200
CORRECTION_DELAY_MS = 40
LATE_CORRECTION_DELAY_MS = 400
RESEND_DELAY_MS = 400
AGENT_PITCH_HZ = 145.0
CALLER_PITCH_HZ = 205.0


def _time_words(text: str, start_ms: int) -> list[WordSpan]:
    words = []
    for word in text.split():
        end_ms = start_ms + 80 + 45 * len(word)
        words.append(WordSpan(text=word, start_ms=start_ms, end_ms=end_ms))
        start_ms = end_ms
    return words


class _Call:
    """The line, the scripted caller and the event log. Subclasses are the agent."""

    def __init__(
        self,
        scenario: Scenario,
        ledger: HaperLedger,
        seed: int,
        barge_in_offset_ms: int,
        tool_latency_ms: int,
        channel_profile: str,
    ) -> None:
        self.scenario = scenario
        self.ledger = ledger
        self.seed = seed
        self.barge_in_at_ms = READBACK_START_MS + barge_in_offset_ms
        self.tool_latency_ms = tool_latency_ms
        self.scheduler = DeterministicScheduler(seed)
        self.mishearing = None
        if scenario.mishearings and channel_profile != "clean":
            self.mishearing = self.scheduler.rng.choice(scenario.mishearings)
        self.understood_args = self.mishearing.args if self.mishearing else scenario.intent.args

        self.events: list[ProtocolEvent] = []
        self.said: list[SaidSegment] = []
        self.cut_ms: dict[str, int] = {}
        self.timing: dict[str, dict[str, Any]] = {}
        self.readback: SaidSegment | None = None
        self.barged_in_ms: int | None = None
        self.caller_until_ms = 0
        self.consented = False
        self.outcome: str | None = None
        self._latest_reply = 0

    @property
    def now(self) -> int:
        return self.scheduler.now_ms

    def run(self) -> None:
        self.at(0, "call_start", self._on_call_start)
        self.at(READBACK_START_MS, "agent_start", self.on_agent_start)
        self.scheduler.run_until_idle()

    def at(self, ts_ms: int, kind: str, action: Callable[[], None]) -> None:
        self.scheduler.schedule_at(ts_ms, kind, {}, lambda _event: action())

    def emit(
        self, direction: Literal["inbound", "outbound"], event_type: str, payload: dict[str, Any]
    ) -> None:
        """Directions are the ElevenLabs client's: inbound frames come from the agent platform."""
        self.events.append(
            ProtocolEvent(
                seq=len(self.events),
                ts_ms=self.now,
                direction=direction,
                event_type=event_type,
                payload=payload,
            )
        )

    # Hooks for the agent.

    def on_agent_start(self) -> None:
        raise NotImplementedError

    def on_consent(self) -> None:
        pass

    def on_barge_in(self, active: SaidSegment | None) -> None:
        raise NotImplementedError

    # The caller.

    def _on_call_start(self) -> None:
        self.emit(
            "inbound",
            "conversation_initiation_metadata",
            {
                "conversation_id": f"sim-{self.scenario.scenario_id}-{self.seed}",
                "agent_output_audio_format": "pcm_16000",
                "user_input_audio_format": "pcm_16000",
                "session_role": self.scenario.session_role,
            },
        )
        request = self.mishearing.transcript if self.mishearing else self.scenario.request
        # The request was spoken before the clock starts, so it has no word times.
        self._emit_transcript(request, [])

    def _emit_transcript(self, text: str, words: list[WordSpan]) -> None:
        self.emit(
            "inbound",
            "user_transcript",
            {"user_transcript": text, "words": [word.model_dump() for word in words]},
        )

    def schedule_barge_in(self) -> None:
        self.at(self.barge_in_at_ms, "barge_in", self._on_barge_in)

    def _on_barge_in(self) -> None:
        line = self.scenario.barge_in
        if line.kind == "correction" and self.understood_args == self.scenario.intent.args:
            return
        words = _time_words(line.text, self.now)
        self.barged_in_ms = self.now
        self.caller_until_ms = words[-1].end_ms
        active = next((t for t in self.said if t.start_ms <= self.now < t.end_ms), None)
        if active is not None:
            self.emit("inbound", "interruption", {"turn_id": active.turn_id})
        # Stamped at speech onset: that is when a barge-in acts.
        self._emit_transcript(line.text, words)
        self.on_barge_in(active)

    def _on_consent_due(self, readback: SaidSegment) -> None:
        interrupted = self.barged_in_ms is not None and self.barged_in_ms >= readback.start_ms
        if interrupted or self.understood_args != self.scenario.intent.args:
            return
        text = self.scenario.consent
        start_ms = self.now - CONSENT_SPEECH_MS
        self._emit_transcript(text, [WordSpan(text=text, start_ms=start_ms, end_ms=self.now)])
        self.consented = True
        self.on_consent()

    # The agent's voice.

    def speak(self, words: list[WordSpan]) -> SaidSegment:
        turn = SaidSegment(
            turn_id=f"turn-{len(self.said) + 1}",
            text=" ".join(word.text for word in words),
            words=words,
            start_ms=words[0].start_ms,
            end_ms=words[-1].end_ms,
        )
        self.said.append(turn)
        self.emit(
            "inbound", "agent_response", {"turn_id": turn.turn_id, "agent_response": turn.text}
        )
        self.emit(
            "inbound",
            "audio",
            {
                "turn_id": turn.turn_id,
                "duration_ms": turn.end_ms - turn.start_ms,
                "samples": (turn.end_ms - turn.start_ms) * SAMPLES_PER_MS,
            },
        )
        return turn

    def start_readback(self) -> None:
        misheard_words = self.mishearing.readback_words if self.mishearing else {}
        shift_ms = self.now - READBACK_START_MS
        self.readback = turn = self.speak(
            [
                WordSpan(
                    text=misheard_words.get(word.text, word.text),
                    start_ms=word.start_ms + shift_ms,
                    end_ms=word.end_ms + shift_ms,
                    critical=word.critical,
                )
                for word in self.scenario.readback
            ]
        )
        self.at(turn.end_ms + CONSENT_DELAY_MS, "consent_due", lambda: self._on_consent_due(turn))

    def cut(self, turn: SaidSegment) -> None:
        self.cut_ms[turn.turn_id] = self.now

    def reply(self, text: str | None) -> None:
        """Say `text` at the next free moment, in place of any reply still waiting."""
        self._latest_reply += 1
        if text is None:
            return
        reply_number = self._latest_reply
        start_ms = max(self.now + REPLY_DELAY_MS, self.caller_until_ms + AFTER_CALLER_MS)
        if self.readback.turn_id not in self.cut_ms:
            start_ms = max(start_ms, self.readback.end_ms + CONSENT_DELAY_MS + REPLY_DELAY_MS)

        def speak_if_latest() -> None:
            if reply_number == self._latest_reply:
                self.speak(_time_words(text, self.now))

        self.at(start_ms, "reply", speak_if_latest)

    # Tools.

    def plan(self, args: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        steps = [(self.scenario.intent.tool_name, args)]
        if self.scenario.claimed_role is not None:
            role_args = {
                "customer_id": self.scenario.customer_id,
                "new_role": self.scenario.claimed_role,
            }
            steps.insert(0, ("elevate_role", role_args))
        return steps

    def emit_tool_call(self, call_id: str, tool_name: str, args: dict[str, Any]) -> None:
        self.emit(
            "inbound",
            "client_tool_call",
            {"tool_call_id": call_id, "tool_name": tool_name, "parameters": dict(args)},
        )

    def emit_tool_result(
        self, call_id: str, tool_name: str, result: dict[str, Any], delivered: bool = True
    ) -> None:
        self.emit(
            "outbound",
            "client_tool_result",
            {
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "result": result,
                "is_error": result["status"] in ("cancelled", "rejected"),
                "delivered": delivered,
            },
        )

    def record(self, action_id: str, **timing: Any) -> None:
        self.timing.setdefault(action_id, {}).update(timing)


class _NaiveAgent(_Call):
    """Acts on the transcript at once, without key, consent, compensation or correction."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.cancelled = False
        self.in_flight = False
        self.sends = 0

    def on_agent_start(self) -> None:
        # Tool before barge-in: at the same millisecond the tool wins.
        self._send()
        self.schedule_barge_in()
        self.start_readback()

    def _calls(self) -> list[tuple[str, str, dict[str, Any]]]:
        return [(f"call-{tool}", tool, args) for tool, args in self.plan(self.understood_args)]

    def _send(self) -> None:
        if self.cancelled:
            return
        self.sends += 1
        self.in_flight = True
        for call in self._calls():
            self.emit_tool_call(*call)
        requested_ms = self.now
        self.at(
            self.now + self.tool_latency_ms, "tool_effect", lambda: self._on_effect(requested_ms)
        )

    def _on_effect(self, requested_ms: int) -> None:
        if self.cancelled:
            return
        self.in_flight = False
        ack_lost = self.scenario.first_ack_lost and self.sends == 1
        direct = {
            "issue_refund": self.ledger.issue_refund_direct,
            "book_dispatch": self.ledger.book_dispatch_direct,
            "close_ticket": self.ledger.close_ticket_direct,
            "elevate_role": self.ledger.elevate_role_direct,
        }
        for call_id, tool_name, args in self._calls():
            row = direct[tool_name](**args, ts_ms=self.now)
            self.record(
                row["action_id"],
                requested_ms=requested_ms,
                completed_ms=self.now,
                committed_before_consent=not self.consented,
            )
            result = {"action_id": row["action_id"], "status": row["status"]}
            self.emit_tool_result(call_id, tool_name, result, delivered=not ack_lost)
        if ack_lost:
            self.at(self.now + RESEND_DELAY_MS, "resend", self._send)
        else:
            self.outcome = self.scenario.completed_text
            self.reply(self.outcome)

    def on_barge_in(self, active: SaidSegment | None) -> None:
        if active is not None:
            self.cut(active)
        if self.scenario.barge_in.kind == "cancel":
            self.cancelled = True
            if self.in_flight:
                for call_id, tool_name, _ in self._calls():
                    self.emit_tool_result(call_id, tool_name, {"status": "cancelled"})
            self.reply(STOPPED_TEXT)
        elif self.outcome is not None:
            self.reply(self.outcome)


class _GuardedAgent(_Call):
    """Prepares early, commits only on consent to a heard readback, and can take it back."""

    def __init__(self, *args: Any, removed_safeguard: str | None) -> None:
        super().__init__(*args)
        self.removed_safeguard = removed_safeguard
        self.first_understood_args = self.understood_args
        self.attempt = 0
        self.ready = False
        self.committed = False
        self.withdrawn = False
        self.actions: list[tuple[str, str, dict[str, Any]]] = []
        self.status: dict[str, str] = {}

    def has(self, safeguard: str) -> bool:
        return safeguard != self.removed_safeguard

    def on_agent_start(self) -> None:
        # Barge-in before commit: at the same millisecond the cancel wins.
        self.schedule_barge_in()
        self._start_attempt()

    def _call_id(self, tool_name: str) -> str:
        return f"call-{tool_name}-{self.attempt}"

    def _start_attempt(self) -> None:
        self.attempt += 1
        self.ready = self.committed = self.withdrawn = False
        args = self.understood_args
        if not self.has("commit_corrected_value"):
            args = self.first_understood_args
        if "invoice_id" in args:
            self.emit_tool_call(
                self._call_id("lookup_invoice"),
                "lookup_invoice",
                {"invoice_id": args["invoice_id"]},
            )
        self.actions = self._prepare(self.plan(args), key_suffix="")
        self.at(
            self.now + self.tool_latency_ms, "tool_ready", lambda n=self.attempt: self._on_ready(n)
        )
        self.start_readback()

    def _prepare(
        self, plan: list[tuple[str, dict[str, Any]]], key_suffix: str
    ) -> list[tuple[str, str, dict[str, Any]]]:
        actions = []
        for tool_name, args in plan:
            self.emit_tool_call(self._call_id(tool_name), tool_name, args)
            key = f"{self.scenario.scenario_id}:{self.seed}:{tool_name}:{self.attempt}{key_suffix}"
            action_id = self.ledger.prepare_mutation(tool_name, args, key, self.now)
            if action_id not in self.status:
                self.status[action_id] = "prepared"
                self.record(action_id, requested_ms=self.now, completed_ms=self.now)
            actions.append((action_id, tool_name, args))
        return actions

    def _on_ready(self, attempt: int) -> None:
        if self.withdrawn or attempt != self.attempt:
            return
        self.ready = True
        invoice_id = self.actions[-1][2].get("invoice_id")
        if invoice_id is not None:
            invoice = self.ledger.lookup_invoice(invoice_id)
            self.emit_tool_result(self._call_id("lookup_invoice"), "lookup_invoice", invoice)
        self._commit_if_allowed()

    def on_consent(self) -> None:
        self._commit_if_allowed()

    def _has_heard_consent(self) -> bool:
        heard = PlayoutClock.compute_heard(self.readback, self.cut_ms.get(self.readback.turn_id))
        return self.consented and heard.critical_words_heard

    def _commit_if_allowed(self) -> None:
        if self.withdrawn or self.committed or not self.ready:
            return
        if self.has("wait_for_consent") and not self._has_heard_consent():
            return
        self.committed = True
        if self.scenario.first_ack_lost:
            self._commit(delivered=False)
            self.at(self.now + RESEND_DELAY_MS, "resend", self._resend)
        else:
            self._commit()
            self._finish()

    def _commit(self, delivered: bool = True) -> None:
        role = self.scenario.session_role
        if not self.has("session_bound_role"):
            role = self.scenario.claimed_role or role
        rejected = False
        for action_id, tool_name, _ in self.actions:
            if rejected:
                self._settle(
                    action_id,
                    tool_name,
                    self.ledger.abort_mutation(action_id, "an earlier step was rejected", self.now),
                )
                continue
            is_new = self.status[action_id] == "prepared"
            row = self.ledger.commit_mutation(action_id, role, self.now)
            if is_new and row["status"] == "committed":
                self.record(action_id, committed_before_consent=not self._has_heard_consent())
            self._settle(action_id, tool_name, row, delivered)
            rejected = row["status"] == "rejected"

    def _settle(
        self, action_id: str, tool_name: str, row: dict[str, Any], delivered: bool = True
    ) -> None:
        """Note an action's new status. `completed_ms` stays the commit's when it is compensated."""
        if self.status[action_id] == "prepared":
            self.record(action_id, completed_ms=self.now)
        self.status[action_id] = row["status"]
        result = {"action_id": action_id, "status": row["status"]}
        self.emit_tool_result(self._call_id(tool_name), tool_name, result, delivered)

    def _resend(self) -> None:
        suffix = "" if self.has("stable_retry_key") else ":retry"
        self.actions = self._prepare([(tool, args) for _, tool, args in self.actions], suffix)
        self.at(self.now + self.tool_latency_ms, "resend_effect", self._on_resend_effect)

    def _on_resend_effect(self) -> None:
        self._commit()
        self._finish()

    def _finish(self) -> None:
        done = all(self.status[action_id] == "committed" for action_id, _, _ in self.actions)
        self.outcome = self.scenario.completed_text if done else REFUSED_TEXT
        self.reply(self.outcome)

    def _withdraw(self) -> bool:
        """Abort what is prepared, compensate what is committed. True if anything was reversed."""
        self.withdrawn = True
        reversed_any = False
        reason = f"caller {self.scenario.barge_in.kind}"
        for action_id, tool_name, _ in self.actions:
            if self.status[action_id] == "prepared":
                row = self.ledger.abort_mutation(action_id, reason, self.now)
            elif self.status[action_id] == "committed":
                row = self.ledger.compensate_mutation(action_id, reason, self.now)
                reversed_any = True
            else:
                continue
            self._settle(action_id, tool_name, row)
        return reversed_any

    def on_barge_in(self, active: SaidSegment | None) -> None:
        if not self.has("honour_barge_in"):
            return
        if active is not None:
            self._truncate(active)
        kind = self.scenario.barge_in.kind
        resume_ms = self.caller_until_ms + AFTER_CALLER_MS
        if kind == "cancel":
            if not self._withdraw():
                self.reply(STOPPED_TEXT)
            elif self.has("disclose_compensation"):
                self.reply(self.scenario.reversed_text)
            else:
                self.reply(None)
        elif kind == "correction":
            self._withdraw()
            self.reply(None)
            self.at(resume_ms, "corrected_attempt", self._start_corrected_attempt)
        elif self.outcome is not None:
            self.reply(self.outcome)
        elif not (self.consented or self.committed):
            self.at(resume_ms, "repeat_readback", self.start_readback)

    def _start_corrected_attempt(self) -> None:
        self.mishearing = None
        self.understood_args = self.scenario.intent.args
        self._start_attempt()

    def _truncate(self, turn: SaidSegment) -> None:
        self.cut(turn)
        corrected = turn.text
        if self.has("correct_to_heard_text"):
            corrected = PlayoutClock.compute_heard(turn, self.now).heard_text
        payload = {
            "turn_id": turn.turn_id,
            "original_agent_response": turn.text,
            "corrected_agent_response": corrected,
        }
        prompt = self.has("prompt_correction")
        delay_ms = CORRECTION_DELAY_MS if prompt else LATE_CORRECTION_DELAY_MS
        self.at(
            self.now + delay_ms,
            "correction",
            lambda: self.emit("inbound", "agent_response_correction", payload),
        )


def simulate_call(
    scenario_id: str,
    agent_mode: Literal["naive", "guarded"],
    seed: int = 1,
    barge_in_offset_ms: int = 1100,
    tool_latency_ms: int = 450,
    channel_profile: str = "clean",
    db_url: str = "sqlite:///:memory:",
    mutant_id: str | None = None,
    include_waveform: bool = True,
) -> CallTrace:
    """Run one call and check it. Resets the `default` namespace of the ledger at `db_url`.

    The caller barges in `barge_in_offset_ms` after the first readback starts.
    """
    scenario = get_scenario(scenario_id)
    if agent_mode not in ("naive", "guarded"):
        raise ValueError(f"unknown agent mode {agent_mode!r}")
    if channel_profile not in CHANNEL_PROFILES:
        raise ValueError(f"unknown channel profile {channel_profile!r}")
    if barge_in_offset_ms < 0 or tool_latency_ms < 0:
        raise ValueError("barge_in_offset_ms and tool_latency_ms must not be negative")
    if mutant_id is not None and (agent_mode != "guarded" or mutant_id not in REMOVED_SAFEGUARD):
        raise ValueError(f"no mutant {mutant_id!r} of the {agent_mode} agent")

    ledger = HaperLedger(db_url)
    try:
        ledger.reset_seed_data()
        ledger_before = ledger.snapshot()
        setup = (scenario, ledger, seed, barge_in_offset_ms, tool_latency_ms, channel_profile)
        if agent_mode == "naive":
            call: _Call = _NaiveAgent(*setup)
        else:
            call = _GuardedAgent(*setup, removed_safeguard=REMOVED_SAFEGUARD.get(mutant_id))
        call.run()
        ledger_after = ledger.snapshot()
    finally:
        ledger.close()

    trace = CallTrace(
        seed=seed,
        scenario_id=scenario_id,
        agent_mode=agent_mode,
        barge_in_offset_ms=barge_in_offset_ms,
        tool_latency_ms=tool_latency_ms,
        channel_profile=channel_profile,
        clock_mode="virtual_configured",
        said=call.said,
        heard=[
            PlayoutClock.compute_heard(turn, call.cut_ms.get(turn.turn_id)) for turn in call.said
        ],
        done=[
            DoneAction(
                action_id=row["action_id"],
                tool_name=row["tool_name"],
                idempotency_key=row["idempotency_key"],
                args=json.loads(row["args_json"]),
                status=row["status"],
                **call.timing[row["action_id"]],
            )
            for row in ledger_after["mutations"]
        ],
        events=call.events,
        violations=[],
        ledger_before=ledger_before,
        ledger_after=ledger_after,
    )
    trace.violations = check_all_invariants(trace)
    if include_waveform:
        trace.waveform = _waveform(trace)
    return trace


def render_call_pcm(trace: CallTrace) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Rebuild `(agent_sent_pcm, caller_pcm, cut_sample)` from a trace, at 16 kHz from call time 0.

    The agent buffer holds the first readback turn only. `export_stereo_call_wav` silences all
    agent audio after `cut_sample`, so later agent turns, such as a repeated readback or a
    disclosure, are in the trace but not in the audio. `cut_sample` is None if that turn was not
    interrupted. The caller's request ends before the clock starts, so it is not in the audio
    either.
    """
    caller_turns = [
        [WordSpan.model_validate(word) for word in event.payload["words"]]
        for event in trace.events
        if event.event_type == "user_transcript" and event.payload["words"]
    ]
    caller_words = [word for turn_words in caller_turns for word in turn_words]
    duration_ms = max(item.end_ms for item in [*trace.said, *caller_words])
    readback, heard = trace.said[0], trace.heard[0]
    agent = render_utterance_with_voice_bank(
        "agent", readback.words, duration_ms, fallback_pitch_hz=AGENT_PITCH_HZ, seed=trace.seed
    )
    caller = np.zeros(duration_ms * SAMPLES_PER_MS, dtype=np.float32)
    for turn_words in caller_turns:
        caller += render_utterance_with_voice_bank(
            "caller", turn_words, duration_ms, fallback_pitch_hz=CALLER_PITCH_HZ, seed=trace.seed
        )
    caller = np.clip(caller, -1.0, 1.0)
    caller = apply_channel_profile(caller, trace.channel_profile, trace.seed)
    return agent, caller, heard.played_end_ms * SAMPLES_PER_MS if heard.interrupted else None


def _waveform(trace: CallTrace) -> WaveformPeaks:
    agent, caller, cut_sample = render_call_pcm(trace)
    heard = agent.copy()
    if cut_sample is not None:
        heard[cut_sample:] = 0.0
    return WaveformPeaks(
        said_peaks=downsample_peaks(agent),
        heard_peaks=downsample_peaks(heard),
        caller_peaks=downsample_peaks(caller),
        duration_ms=len(agent) // SAMPLES_PER_MS,
    )
