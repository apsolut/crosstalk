import json
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from crosstalk import studio_bundle
from crosstalk.server import app

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
BUNDLE = FRONTEND / "src" / "data" / "fallback.json"
WAV = FRONTEND / "public" / "fallback" / "call.wav"
REFUND = "haper-refund-bargein"
MODES = ("naive", "guarded")


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    return json.loads(BUNDLE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _expanded(committed: dict[str, Any], key: str) -> dict[str, Any]:
    """The replay with its shared events and frames put back in place of their numbers."""
    replay = committed["replays"][key]
    trace = replay["trace"]
    events = [committed["events"][index] for index in trace["events"]]
    frames = [committed["frames"][index] for index in replay["elevenlabs_frames"]]
    return replay | {"trace": trace | {"events": events}, "elevenlabs_frames": frames}


def _key(mode: str, offset: int, latency: int, seed: int) -> str:
    return f"{mode}:{offset}:{latency}:{seed}"


def test_the_command_reproduces_the_committed_files(
    committed: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    json_path, wav_path = tmp_path / "data" / "fallback.json", tmp_path / "public" / "call.wav"
    monkeypatch.setattr(studio_bundle, "BUNDLE_PATH", json_path)
    monkeypatch.setattr(studio_bundle, "WAV_PATH", wav_path)

    studio_bundle.main()

    raw = json_path.read_bytes()
    regenerated = json.loads(raw)
    assert regenerated == committed
    assert b"\r" not in raw
    assert list(regenerated) == sorted(regenerated)
    with wave.open(str(wav_path)) as new, wave.open(str(WAV)) as old:
        assert new.getparams() == old.getparams()


def test_committed_bundle_stays_small() -> None:
    assert BUNDLE.stat().st_size < 3_500_000


def test_scenarios_sweeps_and_mutants_are_the_api_answers(
    committed: dict[str, Any], client: TestClient
) -> None:
    scenarios = client.get("/api/scenarios").json()["scenarios"]
    assert committed["scenarios"] == scenarios
    assert committed["mutants"] == client.get("/api/mutants").json()
    assert set(committed["sweeps"]) == {scenario["id"] for scenario in scenarios}
    for scenario_id, sweeps in committed["sweeps"].items():
        answer = client.post("/api/sweep", json={"scenario_id": scenario_id}).json()
        assert sweeps == {mode: answer[mode] for mode in MODES}


def test_every_refund_cell_has_its_replay_for_both_agents(committed: dict[str, Any]) -> None:
    for mode in MODES:
        for cell in committed["sweeps"][REFUND][mode]["cells"]:
            position = (cell["barge_in_offset_ms"], cell["tool_latency_ms"], cell["seed"])
            trace = committed["replays"][_key(mode, *position)]["trace"]
            assert trace["scenario_id"] == REFUND
            assert trace["agent_mode"] == mode
            assert (trace["barge_in_offset_ms"], trace["tool_latency_ms"], trace["seed"]) == (
                position
            )
            violations = sorted({v["invariant_id"] for v in trace["violations"]})
            assert violations == cell["violation_ids"]


def test_every_offline_slider_step_has_its_replay_at_one_latency(committed: dict[str, Any]) -> None:
    slider = committed["slider"]
    assert slider["step_ms"] == 25
    for offset in range(300, 2401, slider["step_ms"]):
        for mode in MODES:
            key = _key(mode, offset, slider["tool_latency_ms"], slider["seed"])
            assert committed["replays"][key]["trace"]["barge_in_offset_ms"] == offset


def test_a_bundled_replay_is_the_api_answer_without_audio(
    committed: dict[str, Any], client: TestClient
) -> None:
    call = committed["featured"]
    answer = client.post("/api/replay", json=call | {"agent_mode": "naive"}).json()
    answer["trace"]["waveform"] = None
    for frame in answer["elevenlabs_frames"]:
        if frame["type"] == "audio":
            frame["audio_event"]["audio_base_64"] = ""
    answer["wav_url"] = "/fallback/call.wav"
    key = _key("naive", call["barge_in_offset_ms"], call["tool_latency_ms"], call["seed"])
    assert _expanded(committed, key) == answer


def test_only_the_featured_call_has_audio_and_it_is_that_call(
    committed: dict[str, Any], client: TestClient
) -> None:
    call = committed["featured"]
    naive_featured = _key(
        "naive", call["barge_in_offset_ms"], call["tool_latency_ms"], call["seed"]
    )
    assert committed["replays"][naive_featured]["wav_url"] == "/fallback/call.wav"
    # Intermediate 25 ms slider sub-steps (e.g. 1000 ms) have no separate WAV
    assert committed["replays"]["naive:1000:150:100"]["wav_url"] is None

    # Every 6x6 Race Map cell across all 5 CX scenarios (+ PSTN homophone) has a valid stereo WAV
    with_audio = [key for key, replay in committed["replays"].items() if replay["wav_url"]]
    assert len(with_audio) == 6 * 2 * 36  # (5 clean + 1 pstn_8khz_mulaw) * 2 modes * 36 cells
    trace = committed["replays"][naive_featured]["trace"]
    assert trace["violations"]
    checked_files: set[Path] = set()
    for key in with_audio:
        wav_rel = committed["replays"][key]["wav_url"].lstrip("/")
        wav_file = WAV.parents[1] / wav_rel
        if wav_file in checked_files:
            continue
        checked_files.add(wav_file)
        assert wav_file.is_file(), f"missing static fallback WAV {wav_file}"
        with wave.open(str(wav_file)) as wav:
            assert wav.getnchannels() == 2
            assert wav.getnframes() > 4000
    with wave.open(str(WAV)) as wav:
        end_ms = max(turn["end_ms"] for turn in trace["said"])
        assert wav.getnframes() * 1000 // wav.getframerate() >= end_ms


def test_bundle_holds_no_waveform_and_no_audio_data(committed: dict[str, Any]) -> None:
    for replay in committed["replays"].values():
        assert replay["trace"]["waveform"] is None
    for frame in committed["frames"]:
        if frame["type"] == "audio":
            assert frame["audio_event"]["audio_base_64"] == ""
