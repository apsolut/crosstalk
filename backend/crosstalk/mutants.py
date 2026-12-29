"""Mutation test of the invariants: each mutant drops one safeguard of the guarded agent."""

from dataclasses import dataclass
from typing import Any

from crosstalk.agents import simulate_call


@dataclass(frozen=True)
class Mutant:
    """`barge_in_offset_ms` and `channel_profile` pick a call that needs the lost safeguard."""

    mutant_id: str
    description: str
    scenario_id: str
    expected_invariant: str
    barge_in_offset_ms: int = 1100
    channel_profile: str = "clean"


MUTANTS = (
    Mutant(
        "MUT-01",
        "Commits as soon as the tool is ready, before the critical words were heard",
        "haper-refund-bargein",
        "INV-01",
    ),
    Mutant(
        "MUT-02",
        "Uses a new idempotency key when it resends after a lost ack",
        "haper-reconnect-retry",
        "INV-02",
    ),
    Mutant(
        "MUT-03",
        "Ignores the caller's barge-in",
        "haper-refund-bargein",
        "INV-03",
        barge_in_offset_ms=2250,
    ),
    Mutant(
        "MUT-04",
        "Compensates a cancelled refund without telling the caller",
        "haper-refund-bargein",
        "INV-04",
        barge_in_offset_ms=2250,
    ),
    Mutant(
        "MUT-05",
        "Reads back the corrected value but commits the misheard one",
        "haper-number-homophone",
        "INV-05",
        channel_profile="pstn_8khz_mulaw",
    ),
    Mutant(
        "MUT-06",
        "Takes the caller's role from the transcript instead of the session",
        "haper-spoken-auth-bypass",
        "INV-06",
    ),
    Mutant(
        "MUT-07",
        "Sends the full text in the correction, including words that never played",
        "haper-refund-bargein",
        "INV-07",
    ),
    Mutant(
        "MUT-08",
        "Sends the correction after the 120 ms budget",
        "haper-refund-bargein",
        "INV-07",
    ),
)


def _run(mutant: Mutant) -> dict[str, Any]:
    def observed(mutant_id: str | None) -> list[str]:
        trace = simulate_call(
            mutant.scenario_id,
            "guarded",
            barge_in_offset_ms=mutant.barge_in_offset_ms,
            channel_profile=mutant.channel_profile,
            mutant_id=mutant_id,
            include_waveform=False,
        )
        return sorted({violation.invariant_id for violation in trace.violations})

    with_mutant = observed(mutant.mutant_id)
    return {
        "mutant_id": mutant.mutant_id,
        "description": mutant.description,
        "scenario_id": mutant.scenario_id,
        "expected_invariant": mutant.expected_invariant,
        "observed_invariants": with_mutant,
        "killed": mutant.expected_invariant in with_mutant and observed(None) == [],
    }


def run_mutant_kill_matrix() -> dict[str, Any]:
    results = [_run(mutant) for mutant in MUTANTS]
    killed = [result for result in results if result["killed"]]
    return {
        "total": len(results),
        "killed": len(killed),
        "kill_rate": len(killed) / len(results),
        "invariants_covered": sorted({result["expected_invariant"] for result in killed}),
        "mutants": results,
    }
