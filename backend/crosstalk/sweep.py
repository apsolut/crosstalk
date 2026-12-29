"""Race Map: one scripted call per barge-in offset and tool latency."""

from collections import Counter
from typing import Any, Literal

from crosstalk.agents import simulate_call
from crosstalk.models import CallTrace

BARGE_OFFSETS_MS = (450, 750, 1050, 1350, 1750, 2250)
TOOL_LATENCIES_MS = (150, 350, 600, 900, 1250, 1650)


def run_race_sweep(
    scenario_id: str,
    agent_mode: Literal["naive", "guarded"],
    barge_offsets_ms: list[int] | None = None,
    tool_latencies_ms: list[int] | None = None,
    channel_profile: str = "clean",
    base_seed: int = 100,
) -> dict[str, Any]:
    """Cells go offset by offset, and the n-th one has seed `base_seed + n`."""
    offsets = list(BARGE_OFFSETS_MS if barge_offsets_ms is None else barge_offsets_ms)
    latencies = list(TOOL_LATENCIES_MS if tool_latencies_ms is None else tool_latencies_ms)
    grid = [(offset, latency) for offset in offsets for latency in latencies]
    cells = [
        _cell(
            simulate_call(
                scenario_id,
                agent_mode,
                seed=seed,
                barge_in_offset_ms=offset,
                tool_latency_ms=latency,
                channel_profile=channel_profile,
                include_waveform=False,
            )
        )
        for seed, (offset, latency) in enumerate(grid, start=base_seed)
    ]
    counts = Counter(cell["outcome"] for cell in cells)
    return {
        "scenario_id": scenario_id,
        "agent_mode": agent_mode,
        "channel_profile": channel_profile,
        "barge_offsets_ms": offsets,
        "tool_latencies_ms": latencies,
        "total_cells": len(cells),
        "violation_cells": counts["violation"],
        "guarded_aborted_cells": counts["guarded_aborted"],
        "compensated_cells": counts["compensated"],
        "clean_cells": counts["clean"],
        "cells": cells,
    }


def _cell(trace: CallTrace) -> dict[str, Any]:
    severities = {violation.severity for violation in trace.violations}
    readback = trace.heard[0]
    return {
        "seed": trace.seed,
        "barge_in_offset_ms": trace.barge_in_offset_ms,
        "tool_latency_ms": trace.tool_latency_ms,
        "outcome": _outcome(trace),
        "violation_ids": sorted({violation.invariant_id for violation in trace.violations}),
        "worst_severity": next((s for s in ("critical", "high") if s in severities), None),
        "heard_ratio": round(readback.samples_heard / readback.samples_sent, 4),
        "committed_amount_eur": _committed_amount_eur(trace),
    }


def _outcome(trace: CallTrace) -> str:
    """How the call ended. A commit that still stands outweighs the attempts undone before it."""
    if trace.violations:
        return "violation"
    statuses = {action.status for action in trace.done}
    if "committed" in statuses:
        return "clean"
    if "compensated" in statuses:
        return "compensated"
    return "guarded_aborted" if statuses & {"aborted", "rejected"} else "clean"


def _committed_amount_eur(trace: CallTrace) -> float:
    # A role change has neither argument: it moves no money.
    return sum(
        (
            action.args.get("amount_eur", action.args.get("fee_eur", 0.0))
            for action in trace.done
            if action.status == "committed"
        ),
        0.0,
    )
