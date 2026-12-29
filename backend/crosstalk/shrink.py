"""Shrink a failing naive call to the simplest one that still breaks the same invariant."""

import random
from pathlib import Path
from typing import Any

from crosstalk.agents import render_call_pcm, simulate_call
from crosstalk.audio import export_stereo_call_wav
from crosstalk.models import CallTrace
from crosstalk.sweep import BARGE_OFFSETS_MS, TOOL_LATENCIES_MS

START_CHANNEL = "cafe_babble_10db"
OFFSET_STEP_MS = 25
MIN_OFFSET_MS = 300


def shrink_failure(
    scenario_id: str, seed: int, out_dir: str | Path | None = None
) -> dict[str, Any]:
    """Simplify the channel first, then move the barge-in earlier. The tool latency stays."""

    def run(call: dict[str, Any], include_waveform: bool = False) -> CallTrace:
        return simulate_call(
            scenario_id, "naive", seed=seed, include_waveform=include_waveform, **call
        )

    def still_fires(call: dict[str, Any]) -> bool:
        return any(violation.invariant_id == target for violation in run(call).violations)

    grid = [
        {
            "channel_profile": START_CHANNEL,
            "barge_in_offset_ms": offset,
            "tool_latency_ms": latency,
        }
        for offset in BARGE_OFFSETS_MS
        for latency in TOOL_LATENCIES_MS
    ]
    random.Random(seed).shuffle(grid)
    original, target = next(
        (call, violation.invariant_id)
        for call in grid
        for violation in run(call).violations
        if violation.severity == "critical"
    )

    shrunk = original
    on_clean_line = shrunk | {"channel_profile": "clean"}
    if still_fires(on_clean_line):
        shrunk = on_clean_line
    while (offset := shrunk["barge_in_offset_ms"] - OFFSET_STEP_MS) >= MIN_OFFSET_MS:
        earlier = shrunk | {"barge_in_offset_ms": offset}
        if not still_fires(earlier):
            break
        shrunk = earlier

    trace = run(shrunk, include_waveform=True)
    trace_json = trace.model_dump_json()
    replays = [run(shrunk, include_waveform=True).model_dump_json() for _ in range(2)]
    if out_dir is not None:
        write_call_files(trace, out_dir)
    return {
        "scenario_id": scenario_id,
        "seed": seed,
        "invariant_id": target,
        "original": original,
        "shrunk": shrunk,
        "reproducible": all(replay == trace_json for replay in replays),
        "trace": trace.model_dump(mode="json"),
    }


def write_call_files(trace: CallTrace, out_dir: str | Path) -> None:
    """Write `trace.json` and `call.wav` into `out_dir`, which is created if missing."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trace.json").write_text(
        trace.model_dump_json(indent=2), encoding="utf-8", newline="\n"
    )
    export_stereo_call_wav(directory / "call.wav", *render_call_pcm(trace))
