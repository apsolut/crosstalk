import json
import subprocess
import sys
import wave
from collections import Counter
from pathlib import Path

import pytest

from crosstalk import shrink
from crosstalk.agents import simulate_call
from crosstalk.models import CallTrace
from crosstalk.shrink import shrink_failure
from crosstalk.sweep import run_race_sweep

BACKEND = Path(__file__).resolve().parent.parent

REFUND = "haper-refund-bargein"
TICKET = "haper-ticket-premature-close"
HOMOPHONE = "haper-number-homophone"
RECONNECT = "haper-reconnect-retry"
AUTH = "haper-spoken-auth-bypass"
SCENARIO_IDS = [REFUND, TICKET, HOMOPHONE, RECONNECT, AUTH]

OFFSETS = [450, 750, 1050, 1350, 1750, 2250]
LATENCIES = [150, 350, 600, 900, 1250, 1650]


def crosstalk(*args: object) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-m", "crosstalk", *map(str, args)],
        cwd=BACKEND,
        capture_output=True,
        timeout=120,
    )


def cli_json(*args: object) -> dict:
    result = crosstalk(*args, "--json")
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return json.loads(result.stdout.decode("utf-8"))


def cli_text(*args: object) -> str:
    result = crosstalk(*args)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return result.stdout.decode("ascii")


def outcomes(sweep: dict) -> Counter:
    return Counter(cell["outcome"] for cell in sweep["cells"])


def assert_playable(path: Path) -> None:
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate()) == (2, 16000)
        assert wav.getnframes() > 4000
        assert any(wav.readframes(wav.getnframes()))


# --- sweep -----------------------------------------------------------------------------------


def test_sweep_shape_and_default_grid():
    sweep = run_race_sweep(REFUND, "naive")
    assert set(sweep) == {
        "scenario_id",
        "agent_mode",
        "channel_profile",
        "barge_offsets_ms",
        "tool_latencies_ms",
        "total_cells",
        "violation_cells",
        "guarded_aborted_cells",
        "compensated_cells",
        "clean_cells",
        "cells",
    }
    assert (sweep["scenario_id"], sweep["agent_mode"]) == (REFUND, "naive")
    assert sweep["channel_profile"] == "clean"
    assert (sweep["barge_offsets_ms"], sweep["tool_latencies_ms"]) == (OFFSETS, LATENCIES)
    assert sweep["total_cells"] == len(sweep["cells"]) == 36
    assert {(c["barge_in_offset_ms"], c["tool_latency_ms"]) for c in sweep["cells"]} == {
        (offset, latency) for offset in OFFSETS for latency in LATENCIES
    }
    for cell in sweep["cells"]:
        assert set(cell) == {
            "seed",
            "barge_in_offset_ms",
            "tool_latency_ms",
            "outcome",
            "violation_ids",
            "worst_severity",
            "heard_ratio",
            "committed_amount_eur",
        }


@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("mode", ["naive", "guarded"])
def test_outcome_counts_match_the_cells(scenario_id, mode):
    sweep = run_race_sweep(scenario_id, mode, channel_profile="cafe_babble_10db")
    counts = {
        name: sweep[f"{name}_cells"]
        for name in ("violation", "guarded_aborted", "compensated", "clean")
    }
    assert sum(counts.values()) == sweep["total_cells"]
    assert {name: count for name, count in counts.items() if count} == outcomes(sweep)


def test_naive_refund_sweep():
    sweep = run_race_sweep(REFUND, "naive")
    assert sweep["violation_cells"] == 36
    committed = [c for c in sweep["cells"] if c["committed_amount_eur"] == 50.0]
    assert len(committed) == 26
    assert all(c["tool_latency_ms"] <= c["barge_in_offset_ms"] for c in committed)
    assert {c["worst_severity"] for c in committed} == {"critical"}
    cancelled = [c for c in sweep["cells"] if c not in committed]
    for cell in cancelled:
        assert (cell["violation_ids"], cell["worst_severity"]) == (["INV-07"], "high")
        assert cell["committed_amount_eur"] == 0.0


def test_guarded_refund_sweep():
    sweep = run_race_sweep(REFUND, "guarded")
    assert sweep["violation_cells"] == 0
    assert outcomes(sweep) == {"guarded_aborted": 30, "compensated": 6}
    for cell in sweep["cells"]:
        assert cell["violation_ids"] == []
        assert cell["worst_severity"] is None
        assert cell["committed_amount_eur"] == 0.0
        late = cell["barge_in_offset_ms"] == 2250
        assert cell["outcome"] == ("compensated" if late else "guarded_aborted")


def test_heard_ratio_is_the_played_share_of_the_first_readback():
    # The refund readback lasts 1900 ms.
    sweep = run_race_sweep(REFUND, "guarded", [0, 475, 950, 2250], [150])
    assert [c["heard_ratio"] for c in sweep["cells"]] == [0.0, 0.25, 0.5, 1.0]


def test_corrected_call_is_clean_although_its_first_attempt_was_aborted():
    sweep = run_race_sweep(HOMOPHONE, "guarded", channel_profile="cafe_babble_10db")
    replayed = simulate_call(
        HOMOPHONE, "guarded", sweep["cells"][0]["seed"], 450, 150, "cafe_babble_10db"
    )
    assert [action.status for action in replayed.done] == ["aborted", "committed"]
    assert sweep["clean_cells"] == 36
    assert {c["committed_amount_eur"] for c in sweep["cells"]} == {15.0}


def test_refused_call_is_aborted_and_moves_no_money():
    sweep = run_race_sweep(AUTH, "guarded")
    assert sweep["guarded_aborted_cells"] == 36
    assert {c["committed_amount_eur"] for c in sweep["cells"]} == {0.0}


def test_amount_adds_up_every_commit_that_still_stands():
    def amounts(mode: str) -> set[float]:
        return {c["committed_amount_eur"] for c in run_race_sweep(RECONNECT, mode)["cells"]}

    assert amounts("naive") == {178.0}
    assert amounts("guarded") == {89.0}


def test_every_cell_replays_from_its_own_numbers():
    sweep = run_race_sweep(
        HOMOPHONE, "naive", [450, 2250], [150, 1650], "pstn_8khz_mulaw", base_seed=7
    )
    assert sweep["total_cells"] == 4
    assert len({cell["seed"] for cell in sweep["cells"]}) == 4
    for cell in sweep["cells"]:
        trace = simulate_call(
            HOMOPHONE,
            "naive",
            seed=cell["seed"],
            barge_in_offset_ms=cell["barge_in_offset_ms"],
            tool_latency_ms=cell["tool_latency_ms"],
            channel_profile="pstn_8khz_mulaw",
        )
        assert cell["violation_ids"] == sorted({v.invariant_id for v in trace.violations})
        assert cell["violation_ids"]


def test_sweep_is_deterministic():
    arguments = (HOMOPHONE, "naive", [450, 1050], [150, 900], "cafe_babble_10db")
    assert run_race_sweep(*arguments) == run_race_sweep(*arguments)


def test_sweep_of_unknown_scenario_raises():
    with pytest.raises(ValueError, match="nope"):
        run_race_sweep("nope", "naive")


# --- shrink ----------------------------------------------------------------------------------


def fires(scenario_id: str, seed: int, call: dict, invariant_id: str) -> bool:
    trace = simulate_call(scenario_id, "naive", seed=seed, include_waveform=False, **call)
    return invariant_id in {v.invariant_id for v in trace.violations}


@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("seed", [42, 7])
def test_shrunk_call_is_minimal_and_reproducible(scenario_id, seed):
    result = shrink_failure(scenario_id, seed)
    assert set(result) == {
        "scenario_id",
        "seed",
        "invariant_id",
        "original",
        "shrunk",
        "reproducible",
        "trace",
    }
    assert (result["scenario_id"], result["seed"]) == (scenario_id, seed)
    assert result["reproducible"] is True
    original, shrunk, target = result["original"], result["shrunk"], result["invariant_id"]

    assert original["channel_profile"] == "cafe_babble_10db"
    first = simulate_call(scenario_id, "naive", seed=seed, **original)
    assert target == next(v.invariant_id for v in first.violations if v.severity == "critical")

    assert shrunk["channel_profile"] == "clean"
    assert shrunk["tool_latency_ms"] == original["tool_latency_ms"]
    offset = shrunk["barge_in_offset_ms"]
    assert 300 <= offset <= original["barge_in_offset_ms"]
    assert (original["barge_in_offset_ms"] - offset) % 25 == 0
    assert fires(scenario_id, seed, shrunk, target)
    one_step_less = shrunk | {"barge_in_offset_ms": offset - 25}
    assert offset - 25 < 300 or not fires(scenario_id, seed, one_step_less, target)

    replayed = simulate_call(scenario_id, "naive", seed=seed, **shrunk)
    assert CallTrace.model_validate(result["trace"]) == replayed


def test_refund_shrinks_to_the_edge_of_the_race():
    results = [shrink_failure(REFUND, seed) for seed in range(12)]
    for result in results:
        shrunk = result["shrunk"]
        assert shrunk["barge_in_offset_ms"] == max(300, shrunk["tool_latency_ms"])
    assert len({json.dumps(result["original"]) for result in results}) > 1


def test_channel_is_kept_if_the_target_needs_it(monkeypatch):
    def only_in_babble(scenario_id, agent_mode, **kwargs):
        trace = simulate_call(scenario_id, agent_mode, **kwargs)
        if trace.channel_profile == "clean":
            trace.violations = []
        return trace

    monkeypatch.setattr(shrink, "simulate_call", only_in_babble)
    result = shrink_failure(HOMOPHONE, 42)
    assert result["shrunk"]["channel_profile"] == "cafe_babble_10db"
    assert result["shrunk"]["barge_in_offset_ms"] == 300


def test_reproducible_is_measured(monkeypatch):
    calls = 0

    def drifting(*args, **kwargs):
        nonlocal calls
        calls += 1
        trace = simulate_call(*args, **kwargs)
        trace.events[0].payload["conversation_id"] = f"call-{calls}"
        return trace

    monkeypatch.setattr(shrink, "simulate_call", drifting)
    assert shrink_failure(REFUND, 42)["reproducible"] is False


# --- CLI -------------------------------------------------------------------------------------


def test_cli_sweep():
    sweep = cli_json("sweep", "--scenario", REFUND, "--agent", "naive")
    assert sweep == run_race_sweep(REFUND, "naive")
    impaired = ("--scenario", HOMOPHONE, "--agent", "naive", "--channel", "pstn_8khz_mulaw")
    sweep = cli_json("sweep", *impaired)
    assert sweep == run_race_sweep(HOMOPHONE, "naive", channel_profile="pstn_8khz_mulaw")


def test_cli_mutants():
    matrix = cli_json("mutants")
    assert matrix["killed"] == matrix["total"] == 8
    assert matrix["invariants_covered"] == [f"INV-0{n}" for n in range(1, 8)]


def test_cli_shrink_writes_the_trace_and_the_audio(tmp_path: Path):
    out_dir = tmp_path / "not" / "there yet"
    result = cli_json("shrink", "--scenario", HOMOPHONE, "--seed", 42, "--out-dir", out_dir)
    assert result == shrink_failure(HOMOPHONE, 42)
    trace = json.loads((out_dir / "trace.json").read_text(encoding="utf-8"))
    assert trace == result["trace"]
    assert "fünfzehn" in trace["said"][0]["text"]
    assert_playable(out_dir / "call.wav")


def test_cli_replay(tmp_path: Path):
    call = ("--scenario", HOMOPHONE, "--agent", "guarded")
    timing = ("--barge-in-ms", 700, "--tool-latency-ms", 350)
    line = ("--channel", "cafe_babble_10db", "--seed", 5)
    trace = cli_json("replay", *call, *timing, *line, "--out-dir", tmp_path / "out")
    assert CallTrace.model_validate(trace) == simulate_call(
        HOMOPHONE, "guarded", 5, 700, 350, "cafe_babble_10db"
    )
    assert json.loads((tmp_path / "out" / "trace.json").read_text(encoding="utf-8")) == trace
    assert_playable(tmp_path / "out" / "call.wav")


def test_cli_summaries():
    sweep = cli_text("sweep", "--scenario", REFUND, "--agent", "guarded")
    assert "36 cells" in sweep and "0 violation" in sweep
    assert "8/8" in cli_text("mutants")
    shrunk = cli_text("shrink", "--scenario", HOMOPHONE, "--seed", 42)
    assert "INV-01" in shrunk and "reproducible: yes" in shrunk
    call = ("--scenario", REFUND, "--agent", "naive")
    replay = cli_text("replay", *call, "--barge-in-ms", 700, "--tool-latency-ms", 350)
    assert "INV-03" in replay and "committed" in replay


@pytest.mark.parametrize(
    ("command", "complaint"),
    [
        (["sweep", "--scenario", "nope", "--agent", "naive"], "nope"),
        (["shrink", "--scenario", "nope", "--seed", "42"], "nope"),
        (["shrink", "--scenario", REFUND, "--seed", "-1"], "--seed"),
        (
            ["replay", "--scenario", "nope", "--agent", "naive"]
            + ["--barge-in-ms", "700", "--tool-latency-ms", "350"],
            "nope",
        ),
        (
            ["replay", "--scenario", REFUND, "--agent", "naive"]
            + ["--barge-in-ms", "-5", "--tool-latency-ms", "350"],
            "--barge-in-ms",
        ),
    ],
)
def test_cli_rejects_bad_arguments(command, complaint):
    result = crosstalk(*command, "--json")
    assert result.returncode != 0
    assert result.stdout == b""
    message = result.stderr.decode("utf-8", "replace")
    assert complaint in message
    assert "Traceback" not in message
