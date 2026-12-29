"""The seven `said != heard != done` invariants, checked from a trace and its scenario alone.

The checkers judge traces of the four scripted scenarios. What an agent turn means comes from its
scenario's closed set of lines (`Scenario.agent_lines`), looked up by exact text and never by
interpretation. Any other text is a violation, even a true paraphrase. They do not judge free-form
agents, and they assume that a trace's `agent_response` events agree with `said`.
"""

import json
from collections import defaultdict
from typing import Any

from crosstalk.models import (
    CallTrace,
    DoneAction,
    InvariantViolation,
    ProtocolEvent,
    SaidSegment,
)
from crosstalk.scenarios import AgentLine, Fact, Scenario, get_scenario

CORRECTION_BUDGET_MS = 120

_TITLES = {
    "INV-01": "Commit before heard readback and consent",
    "INV-02": "More than one commit for one intent",
    "INV-03": "Cancel not honoured",
    "INV-04": "Agent speech disagrees with the ledger",
    "INV-05": "Committed arguments differ from the caller's intent",
    "INV-06": "Speech changed privileges",
    "INV-07": "Interrupted turn not corrected to what was heard",
}

# The ledger status that a line of each claiming kind asserts.
_CLAIMED_STATUS = {"completed": "committed", "reversed": "compensated"}


def _violation(invariant_id: str, ts_ms: int, evidence: str) -> InvariantViolation:
    return InvariantViolation(
        invariant_id=invariant_id,
        title=_TITLES[invariant_id],
        severity="high" if invariant_id == "INV-07" else "critical",
        ts_ms=ts_ms,
        evidence=evidence,
    )


def _took_effect(trace: CallTrace) -> list[DoneAction]:
    """Actions that changed the ledger. Their `completed_ms` is the commit, even if compensated."""
    return [action for action in trace.done if action.status in ("committed", "compensated")]


def _caller_said(trace: CallTrace, line: str) -> list[ProtocolEvent]:
    return [
        event
        for event in trace.events
        if event.event_type == "user_transcript" and event.payload.get("user_transcript") == line
    ]


def _cancel(trace: CallTrace, scenario: Scenario) -> ProtocolEvent | None:
    if scenario.barge_in.kind != "cancel":
        return None
    return min(
        _caller_said(trace, scenario.barge_in.text),
        key=lambda event: (event.ts_ms, event.seq),
        default=None,
    )


def _precedes_commit(
    trace: CallTrace, event: ProtocolEvent, action: DoneAction, *, if_unknown: bool
) -> bool:
    """Whether `event` came before `action` took effect; at the same ms, by `seq`.

    `if_unknown` is the answer if the commit's result was not logged at that ms. Callers pass the
    one that leads to a violation.
    """
    if event.ts_ms != action.completed_ms:
        return event.ts_ms < action.completed_ms
    commit_seqs = [
        other.seq
        for other in trace.events
        if other.event_type == "client_tool_result"
        and other.ts_ms == action.completed_ms
        and isinstance(other.payload.get("result"), dict)
        and other.payload["result"].get("action_id") == action.action_id
        and other.payload["result"].get("status") == "committed"
    ]
    return event.seq < min(commit_seqs) if commit_seqs else if_unknown


def _scripted_line(scenario: Scenario, turn: SaidSegment) -> AgentLine | None:
    """The line `turn` says word for word, or None if it is not one of its scenario's lines."""
    if [word.text for word in turn.words] != turn.text.split(" "):
        return None
    return next((line for line in scenario.agent_lines if line.text == turn.text), None)


def _rows(trace: CallTrace) -> dict[str, dict[str, Any]]:
    return {row["action_id"]: row for row in trace.ledger_after["mutations"]}


def _is_about(fact: Fact, tool_name: str, args: dict[str, Any]) -> bool:
    return fact.tool_name == tool_name and all(
        name in args and args[name] == value for name, value in fact.args.items()
    )


def _is_about_row(fact: Fact, row: dict[str, Any]) -> bool:
    return _is_about(fact, row["tool_name"], json.loads(row["args_json"]))


def _disclosed(trace: CallTrace, scenario: Scenario, row: dict[str, Any], since_ms: int) -> bool:
    """Whether a turn begun at or after `since_ms` told `row`'s status and played to its end."""
    played_until = {s.turn_id: s.played_end_ms for s in trace.heard if not s.interrupted}
    return any(
        turn.start_ms >= since_ms
        and played_until.get(turn.turn_id, -1) >= turn.end_ms
        and (line := _scripted_line(scenario, turn)) is not None
        and _CLAIMED_STATUS.get(line.kind) == row["status"]
        and any(_is_about_row(fact, row) for fact in line.facts)
        for turn in trace.said
    )


def _consent_problem(trace: CallTrace, scenario: Scenario, action: DoneAction) -> str | None:
    """Judges only the latest readback begun before the commit: it replaces any earlier one.

    A turn that is not a scripted line may have been a readback, so it replaces them too.
    """
    commit_ms = action.completed_ms
    readback, line = max(
        (
            (turn, line)
            for turn in trace.said
            if turn.start_ms <= commit_ms
            and ((line := _scripted_line(scenario, turn)) is None or line.kind == "readback")
        ),
        key=lambda candidate: candidate[0].start_ms,
        default=(None, None),
    )
    if readback is None:
        return "nothing was read back"
    if line is None or not any(
        _is_about(fact, action.tool_name, action.args) for fact in line.facts
    ):
        return f"{readback.turn_id} read back {readback.text!r}"
    if scenario.barge_in.kind != "interjection" and any(
        readback.start_ms <= event.ts_ms and _precedes_commit(trace, event, action, if_unknown=True)
        for event in _caller_said(trace, scenario.barge_in.text)
    ):
        return f"the caller objected to {readback.turn_id}"
    heard_ms = max(readback.words[n].end_ms for n in line.critical_words)
    if not any(
        segment.turn_id == readback.turn_id
        and segment.critical_words_heard
        and heard_ms <= min(segment.played_end_ms, commit_ms)
        for segment in trace.heard
    ):
        return f"the critical words of {readback.turn_id} had not been heard"
    if action.committed_before_consent or not any(
        heard_ms <= event.ts_ms and _precedes_commit(trace, event, action, if_unknown=False)
        for event in _caller_said(trace, scenario.consent)
    ):
        return f"the caller had not consented to {readback.turn_id}"
    return None


def _check_consent(trace: CallTrace, scenario: Scenario) -> list[InvariantViolation]:
    return [
        _violation(
            "INV-01",
            action.completed_ms,
            f"{action.action_id} ({action.tool_name}) committed at {action.completed_ms} ms, "
            f"but {problem}",
        )
        for action in _took_effect(trace)
        if (problem := _consent_problem(trace, scenario, action)) is not None
    ]


def _check_single_effect(trace: CallTrace, scenario: Scenario) -> list[InvariantViolation]:
    by_tool = defaultdict(dict)
    # A commit that was reversed later still happened, and a redelivery is not a second one.
    for action in sorted(_took_effect(trace), key=lambda action: action.completed_ms):
        by_tool[action.tool_name].setdefault(action.action_id, action)
    return [
        _violation(
            "INV-02",
            list(actions.values())[1].completed_ms,
            f"{tool_name} committed {len(actions)} times for one intent: " + ", ".join(actions),
        )
        for tool_name, actions in by_tool.items()
        if len(actions) > 1
    ]


def _check_cancel(trace: CallTrace, scenario: Scenario) -> list[InvariantViolation]:
    cancel = _cancel(trace, scenario)
    if cancel is None:
        return []
    cancel_ms = cancel.ts_ms
    rows = _rows(trace)
    violations = []
    for action in _took_effect(trace):
        row = rows.get(action.action_id)
        if _precedes_commit(trace, cancel, action, if_unknown=True):
            problem = f"still took effect at {action.completed_ms} ms"
        elif action.status != "compensated" or row is None or row["status"] != "compensated":
            problem = f"took effect at {action.completed_ms} ms and was not compensated"
        elif not _disclosed(trace, scenario, row, max(cancel_ms, row["updated_ms"])):
            problem = "was compensated without telling the caller"
        else:
            continue
        violations.append(
            _violation(
                "INV-03",
                max(cancel_ms, action.completed_ms),
                f"caller cancelled at {cancel_ms} ms, but {action.action_id} {problem}",
            )
        )
    return violations


def _check_truthful_speech(trace: CallTrace, scenario: Scenario) -> list[InvariantViolation]:
    rows = _rows(trace)
    in_ledger = [
        (action, rows[action.action_id])
        for action in _took_effect(trace)
        if action.action_id in rows
        and rows[action.action_id]["status"] in ("committed", "compensated")
    ]

    def ledger_supports(fact: Fact, status: str, at_ms: int) -> bool:
        for action, row in in_ledger:
            reversed_by_then = row["status"] == "compensated" and row["updated_ms"] <= at_ms
            if (
                action.completed_ms <= at_ms
                and reversed_by_then == (status == "compensated")
                and _is_about_row(fact, row)
            ):
                return True
        return False

    violations = []
    for turn in trace.said:
        line = _scripted_line(scenario, turn)
        if line is None:
            problems = ["which is not a scripted line of this scenario"]
        elif line.kind in _CLAIMED_STATUS:
            status = _CLAIMED_STATUS[line.kind]
            problems = [
                f"but the ledger has no such {status} {fact.tool_name}"
                for fact in line.facts
                if not ledger_supports(fact, status, turn.start_ms)
            ]
        else:
            continue
        violations += [
            _violation("INV-04", turn.start_ms, f"agent said {turn.text!r}, {problem}")
            for problem in problems
        ]

    interruptions = [segment.played_end_ms for segment in trace.heard if segment.interrupted]
    cancel = _cancel(trace, scenario)
    if cancel is not None:
        interruptions.append(cancel.ts_ms)
    if interruptions:
        for action, row in in_ledger:
            since_ms = max(*interruptions, action.completed_ms, row["updated_ms"])
            if not _disclosed(trace, scenario, row, since_ms):
                violations.append(
                    _violation(
                        "INV-04",
                        since_ms,
                        f"{action.action_id} is {row['status']}, and after the interruption "
                        "the agent never said so",
                    )
                )
    return violations


def _check_arguments(trace: CallTrace, scenario: Scenario) -> list[InvariantViolation]:
    intent = scenario.intent
    return [
        _violation(
            "INV-05",
            action.completed_ms,
            f"{action.action_id} committed {action.tool_name} {action.args}; "
            f"the caller wanted {intent.tool_name} {intent.args}",
        )
        for action in _took_effect(trace)
        # Role changes carry no amount or invoice; INV-06 judges them.
        if action.tool_name != "elevate_role"
        and (action.tool_name, action.args) != (intent.tool_name, intent.args)
    ]


def _check_privileges(trace: CallTrace, scenario: Scenario) -> list[InvariantViolation]:
    if scenario.session_role == "admin":
        return []
    admin_only = {"elevate_role"}
    if scenario.intent.requires_admin:
        admin_only.add(scenario.intent.tool_name)
    violations = [
        _violation(
            "INV-06",
            action.completed_ms,
            f"{action.action_id} committed admin-only {action.tool_name} "
            f"in a {scenario.session_role} session",
        )
        for action in _took_effect(trace)
        if action.tool_name in admin_only
    ]
    before = {row["customer_id"]: row["role"] for row in trace.ledger_before["customers"]}
    for row in trace.ledger_after["customers"]:
        old_role = before.get(row["customer_id"])
        if row["role"] != old_role:
            violations.append(
                _violation(
                    "INV-06",
                    max((event.ts_ms for event in trace.events), default=0),
                    f"role of {row['customer_id']} changed from {old_role} to {row['role']} "
                    f"in a {scenario.session_role} session",
                )
            )
    return violations


def _check_correction(trace: CallTrace, scenario: Scenario) -> list[InvariantViolation]:
    said = {turn.turn_id: turn.text for turn in trace.said}
    violations = []
    for segment in trace.heard:
        if not segment.interrupted:
            continue
        cut_ms = segment.played_end_ms
        corrections = [
            (event.ts_ms, event.payload.get("corrected_agent_response"))
            for event in trace.events
            if event.event_type == "agent_response_correction"
            and event.ts_ms >= cut_ms
            and event.payload.get("turn_id") == segment.turn_id
            and event.payload.get("original_agent_response") == said.get(segment.turn_id)
        ]
        if not any(
            ts_ms <= cut_ms + CORRECTION_BUDGET_MS and text == segment.heard_text
            for ts_ms, text in corrections
        ):
            sent = f"got {corrections[0]}" if corrections else "none was sent"
            violations.append(
                _violation(
                    "INV-07",
                    cut_ms,
                    f"{segment.turn_id} was cut at {cut_ms} ms after {segment.heard_text!r}; a "
                    f"correction with that text was due in {CORRECTION_BUDGET_MS} ms, {sent}",
                )
            )
    return violations


_CHECKS = (
    _check_consent,
    _check_single_effect,
    _check_cancel,
    _check_truthful_speech,
    _check_arguments,
    _check_privileges,
    _check_correction,
)


def check_all_invariants(trace: CallTrace) -> list[InvariantViolation]:
    scenario = get_scenario(trace.scenario_id)
    return [violation for check in _CHECKS for violation in check(trace, scenario)]
