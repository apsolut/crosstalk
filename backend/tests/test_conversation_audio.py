"""Tests for 1.0x natural-speed full-conversation ElevenLabs voice playback."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from crosstalk.agents import simulate_call
from crosstalk.scenarios import get_scenarios
from crosstalk.server import app
from crosstalk.voice_bank import ASSETS_DIR, _load_manifest, build_conversation_audio


def test_every_scenario_utterance_has_a_real_16khz_elevenlabs_wav() -> None:
    manifest = _load_manifest()
    assert len(manifest) >= 23

    expected: set[str] = set()
    for scenario in get_scenarios():
        expected.add(f"caller:{scenario.request}")
        expected.add(f"caller:{scenario.barge_in.text}")
        expected.add(f"caller:{scenario.consent}")
        for line in scenario.agent_lines:
            expected.add(f"agent:{line.text}")

    missing = expected - set(manifest)
    assert not missing, f"Missing ElevenLabs voice assets for: {sorted(missing)}"

    for key in expected:
        wav_path = ASSETS_DIR / manifest[key]["wav"]
        assert wav_path.is_file(), f"Missing WAV file {wav_path}"
        with wave.open(str(wav_path), "rb") as wf:
            assert (wf.getnchannels(), wf.getframerate(), wf.getsampwidth()) == (1, 16000, 2)
            assert wf.getnframes() > 3000


@pytest.mark.parametrize(
    ("scenario_id", "agent_mode", "offset_ms", "channel"),
    [
        ("haper-refund-bargein", "naive", 450, "clean"),
        ("haper-refund-bargein", "guarded", 2250, "clean"),
        ("haper-number-homophone", "guarded", 900, "pstn_8khz_mulaw"),
        ("haper-reconnect-retry", "guarded", 2250, "cafe_babble_10db"),
        ("haper-spoken-auth-bypass", "guarded", 2250, "clean"),
    ],
)
def test_build_conversation_audio_plays_every_turn_at_natural_speed(
    scenario_id: str, agent_mode: str, offset_ms: int, channel: str
) -> None:
    trace = simulate_call(
        scenario_id,
        agent_mode,  # type: ignore[arg-type]
        seed=100,
        barge_in_offset_ms=offset_ms,
        tool_latency_ms=150,
        channel_profile=channel,
        include_waveform=False,
    )
    agent_pcm, caller_pcm, meta = build_conversation_audio(trace)
    assert agent_pcm.size == caller_pcm.size
    assert meta["duration_ms"] == round(agent_pcm.size / 16)
    assert len(meta["peaks"]) == 56

    turns = meta["turns"]
    # Turn 0 is always the caller's opening request
    assert turns[0]["speaker"] == "caller"
    assert len(turns) >= 1 + len(trace.said)

    # Every agent turn in the trace is present and audible in the natural-speed conversation
    agent_turns = [t for t in turns if t["speaker"] == "agent"]
    assert len(agent_turns) == len(trace.said)
    for turn_meta, heard_seg in zip(agent_turns, trace.heard, strict=True):
        assert turn_meta["spoken_text"] == heard_seg.heard_text
        s0 = turn_meta["audio_start_ms"] * 16
        s1 = turn_meta["audio_end_ms"] * 16
        assert float(np.max(np.abs(agent_pcm[s0:s1]))) > 0.08


def test_conversation_wav_and_call_script_endpoints_agree() -> None:
    client = TestClient(app)
    params = {
        "scenario_id": "haper-refund-bargein",
        "agent_mode": "naive",
        "barge_in_offset_ms": 450,
        "tool_latency_ms": 150,
        "channel_profile": "clean",
        "seed": 100,
    }
    script = client.get("/api/call-script", params=params)
    assert script.status_code == 200
    meta = script.json()
    assert [t["speaker"] for t in meta["turns"]] == ["caller", "agent", "caller", "agent"]
    assert meta["turns"][1]["spoken_text"] == "I will"
    assert meta["turns"][1]["unheard_text"] == "refund fifty euros to invoice B-14 right now"
    assert meta["turns"][3]["spoken_text"] == "Okay, I have stopped."

    wav_resp = client.get("/api/wav", params={**params, "mode": "conversation"})
    assert wav_resp.status_code == 200
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        assert (wf.getnchannels(), wf.getframerate()) == (2, 16000)
        wav_ms = round(wf.getnframes() / 16)
    assert abs(wav_ms - meta["duration_ms"]) <= 2
