import base64
import copy
import io
import json
import time
import wave
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient

from crosstalk import __version__, elevenlabs_adapter
from crosstalk.agents import CHANNEL_PROFILES, render_call_pcm, simulate_call
from crosstalk.elevenlabs_adapter import (
    parse_frame,
    trace_to_elevenlabs_frames,
    verify_protocol_fixtures,
)
from crosstalk.models import CallTrace
from crosstalk.mutants import run_mutant_kill_matrix
from crosstalk.server import app
from crosstalk.shrink import shrink_failure
from crosstalk.sweep import run_race_sweep

REFUND = "haper-refund-bargein"
TICKET = "haper-ticket-premature-close"
RECONNECT = "haper-reconnect-retry"
AUTH = "haper-spoken-auth-bypass"
SCENARIO_IDS = [REFUND, TICKET, "haper-number-homophone", RECONNECT, AUTH]

CALL = {
    "scenario_id": REFUND,
    "agent_mode": "guarded",
    "barge_in_offset_ms": 750,
    "tool_latency_ms": 350,
}

SHAPES = [
    {
        "type": "conversation_initiation_metadata",
        "conversation_initiation_metadata_event": {
            "conversation_id": "conv-1",
            "agent_output_audio_format": "pcm_16000",
            "user_input_audio_format": "pcm_16000",
        },
    },
    {"type": "audio", "audio_event": {"audio_base_64": "AAA=", "event_id": 1}},
    {"type": "user_transcript", "user_transcription_event": {"user_transcript": "Stop!"}},
    {"type": "agent_response", "agent_response_event": {"agent_response": "I will"}},
    {
        "type": "agent_response_correction",
        "agent_response_correction_event": {
            "original_agent_response": "I will refund",
            "corrected_agent_response": "I will",
        },
    },
    {"type": "interruption", "interruption_event": {"event_id": 1}},
    {"type": "ping", "ping_event": {"event_id": 2, "ping_ms": 40}},
    {
        "type": "client_tool_call",
        "client_tool_call": {
            "tool_name": "issue_refund",
            "tool_call_id": "call-1",
            "parameters": {"amount_eur": 50.0},
        },
    },
    {"type": "pong", "event_id": 2},
    {
        "type": "client_tool_result",
        "tool_call_id": "call-1",
        "result": {"status": "aborted"},
        "is_error": False,
    },
    {"user_audio_chunk": "AAA="},
]
SHAPE_IDS = [shape.get("type", "user_audio_chunk") for shape in SHAPES]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def call(**changes: object) -> CallTrace:
    options = CALL | {"seed": 42} | changes
    return simulate_call(options.pop("scenario_id"), options.pop("agent_mode"), **options)


def of_type(frames: list[dict], name: str) -> list[dict]:
    return [frame for frame in frames if frame.get("type") == name]


def key_paths(value: object, prefix: tuple = ()) -> set[tuple]:
    """Every key of a frame, without looking into free-form tool data."""
    if not isinstance(value, dict) or (prefix and prefix[-1] in ("parameters", "result")):
        return {prefix}
    return {path for key, item in value.items() for path in key_paths(item, (*prefix, key))}


# trace_to_elevenlabs_frames


def test_frames_follow_the_call_in_time_order():
    frames = trace_to_elevenlabs_frames(call())
    assert [frame["type"] for frame in frames] == [
        "conversation_initiation_metadata",
        "user_transcript",
        "client_tool_call",
        "client_tool_call",
        "agent_response",
        "audio",
        "client_tool_result",
        "interruption",
        "user_transcript",
        "client_tool_result",
        "agent_response_correction",
        "agent_response",
        "audio",
    ]


def test_frame_order_comes_from_the_event_times_not_the_list_order():
    trace = call()
    shuffled = trace.model_copy(update={"events": trace.events[::-1]})
    assert trace_to_elevenlabs_frames(shuffled) == trace_to_elevenlabs_frames(trace)


@pytest.mark.parametrize("agent_mode", ["naive", "guarded"])
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
def test_frames_have_exactly_the_documented_fields(scenario_id, agent_mode):
    documented = {shape.get("type"): key_paths(shape) for shape in SHAPES}
    frames = trace_to_elevenlabs_frames(call(scenario_id=scenario_id, agent_mode=agent_mode))
    assert frames
    for frame in frames:
        assert key_paths(frame) == documented[frame["type"]]
        parse_frame(json.loads(json.dumps(frame)))


def test_frames_carry_the_values_of_the_call():
    trace = call()
    frames = trace_to_elevenlabs_frames(trace)
    assert of_type(frames, "agent_response_correction") == [
        {
            "type": "agent_response_correction",
            "agent_response_correction_event": {
                "original_agent_response": trace.said[0].text,
                "corrected_agent_response": "I will refund fifty",
            },
        }
    ]
    assert of_type(frames, "client_tool_result")[-1] == {
        "type": "client_tool_result",
        "tool_call_id": "call-issue_refund-1",
        "result": {"action_id": "ACT-000001", "status": "aborted"},
        "is_error": False,
    }


def test_first_readback_audio_is_the_rendered_call_and_later_turns_are_empty():
    trace = call(scenario_id=RECONNECT)
    first, *later = of_type(trace_to_elevenlabs_frames(trace), "audio")
    samples = np.frombuffer(base64.b64decode(first["audio_event"]["audio_base_64"]), "<i2")

    turn = trace.said[0]
    rendered = render_call_pcm(trace)[0][turn.start_ms * 16 : turn.end_ms * 16]
    assert samples.size == trace.heard[0].samples_sent
    np.testing.assert_allclose(samples / 32767, rendered, atol=1 / 32767)
    assert np.abs(samples).max() > 1000
    assert [frame["audio_event"]["audio_base_64"] for frame in later] == ["", ""]


def test_interruption_names_the_audio_it_cuts():
    # The barge-in falls into the second turn: the naive reply after the readback.
    trace = call(agent_mode="naive", barge_in_offset_ms=2600)
    cut_turn = next(n for n, heard in enumerate(trace.heard) if heard.interrupted)
    assert cut_turn == 1
    frames = trace_to_elevenlabs_frames(trace)
    audio_ids = [frame["audio_event"]["event_id"] for frame in of_type(frames, "audio")]
    assert audio_ids == sorted(set(audio_ids))
    (interruption,) = of_type(frames, "interruption")
    assert interruption["interruption_event"]["event_id"] == audio_ids[cut_turn]


# parse_frame


@pytest.mark.parametrize("frame", SHAPES, ids=SHAPE_IDS)
def test_parse_accepts_every_documented_shape(frame):
    parse_frame(frame)


@pytest.mark.parametrize("frame", SHAPES, ids=SHAPE_IDS)
def test_parse_rejects_each_missing_field(frame):
    for path in key_paths(frame):
        broken = copy.deepcopy(frame)
        parent = broken
        for key in path[:-1]:
            parent = parent[key]
        del parent[path[-1]]
        with pytest.raises(ValueError):
            parse_frame(broken)
    for key in frame:
        with pytest.raises(ValueError):
            parse_frame({name: value for name, value in frame.items() if name != key})


@pytest.mark.parametrize(
    "frame",
    [
        {"type": "vad_score_v9", "vad_score_event": {}},
        {"type": ["ping"]},
        {},
        [],
        None,
        "ping",
        {"type": "ping", "ping_event": None},
        {"type": "ping", "ping_event": {"event_id": "2", "ping_ms": 40}},
        {"type": "pong", "event_id": True},
    ],
)
def test_parse_rejects_what_is_not_a_known_message(frame):
    with pytest.raises(ValueError):
        parse_frame(frame)


# verify_protocol_fixtures


def test_the_fixture_conversation_is_verified():
    result = verify_protocol_fixtures()
    assert result["verified"] is True
    assert result["frames_tested"] == len(elevenlabs_adapter.FIXTURE_CONVERSATION)
    assert sorted(result["supported_events"]) == sorted(SHAPE_IDS)
    sent = {frame.get("type") for _, frame in elevenlabs_adapter.FIXTURE_CONVERSATION}
    assert sent >= {
        "interruption",
        "client_tool_call",
        "client_tool_result",
        "agent_response_correction",
        "ping",
        "pong",
    }


def _drop_field(frame):
    del frame["agent_response_correction_event"]["corrected_agent_response"]


def _unknown_type(frame):
    frame["type"] = "interrupted"


def _wrong_id(key):
    def change(frame):
        frame[key] = type(frame[key])(987)

    return change


def _drop_call_id(frame):
    del frame["client_tool_call"]["tool_call_id"]


@pytest.mark.parametrize(
    ("event_type", "corrupt"),
    [
        ("agent_response_correction", _drop_field),
        ("interruption", _unknown_type),
        ("client_tool_call", _drop_call_id),
        ("pong", _wrong_id("event_id")),
        ("client_tool_result", _wrong_id("tool_call_id")),
        ("pong", _unknown_type),
    ],
)
def test_a_corrupted_fixture_is_not_verified(monkeypatch, event_type, corrupt):
    conversation = copy.deepcopy(elevenlabs_adapter.FIXTURE_CONVERSATION)
    corrupt(next(frame for _, frame in conversation if frame.get("type") == event_type))
    monkeypatch.setattr(elevenlabs_adapter, "FIXTURE_CONVERSATION", conversation)

    started = time.monotonic()
    result = verify_protocol_fixtures()
    assert result["verified"] is False
    assert result["frames_tested"] < len(conversation)
    # The bad message ends the exchange; it does not wait for the timeout.
    assert time.monotonic() - started < elevenlabs_adapter.EXCHANGE_TIMEOUT_S / 2


def _malformed(frame):
    """Variants of a fixture message with one part missing or of the wrong JSON type."""
    yield [frame]
    leaves = key_paths(frame)
    for path in sorted(leaves | {leaf[:1] for leaf in leaves}):
        *parents, key = path
        values = [] if key == "result" else [None, True, 0, 1.0, "1", ["pong"]]
        for value in [..., *values]:
            broken = copy.deepcopy(frame)
            parent = broken
            for name in parents:
                parent = parent[name]
            if type(value) is type(parent[key]):
                continue
            if value is ...:
                del parent[key]
            else:
                parent[key] = value
            yield broken


@pytest.mark.parametrize("index", range(len(elevenlabs_adapter.FIXTURE_CONVERSATION)))
def test_no_malformed_fixture_is_verified(client, monkeypatch, index):
    conversation = elevenlabs_adapter.FIXTURE_CONVERSATION
    sender, frame = conversation[index]
    for broken in _malformed(frame):
        with pytest.raises(ValueError):
            parse_frame(broken)
        changed = (*conversation[:index], (sender, broken), *conversation[index + 1 :])
        monkeypatch.setattr(elevenlabs_adapter, "FIXTURE_CONVERSATION", changed)
        response = client.post("/api/elevenlabs/protocol-verify")
        assert response.status_code == 200, broken
        assert response.json()["verified"] is False, broken
        assert response.json()["frames_tested"] == index, broken


def test_a_silent_peer_ends_at_the_timeout(monkeypatch):
    real_serve = elevenlabs_adapter.serve

    def serve_silently(_handler, *args):
        async def silent(ws):
            await ws.wait_closed()

        return real_serve(silent, *args)

    monkeypatch.setattr(elevenlabs_adapter, "serve", serve_silently)
    monkeypatch.setattr(elevenlabs_adapter, "EXCHANGE_TIMEOUT_S", 0.3)
    started = time.monotonic()
    result = verify_protocol_fixtures()
    assert (result["verified"], result["frames_tested"]) == (False, 0)
    assert time.monotonic() - started < 3


# Server


def test_health(client, monkeypatch):
    monkeypatch.delenv("CROSSTALK_POSTGRES_URL", raising=False)
    expected = {
        "status": "ok",
        "version": __version__,
        "clock_note": "virtual_configured",
        "postgres_configured": False,
    }
    assert client.get("/api/health").json() == expected
    monkeypatch.setenv("CROSSTALK_POSTGRES_URL", "postgresql+psycopg://u:p@127.0.0.1:1/x")
    assert client.get("/api/health").json() == expected | {"postgres_configured": True}


def test_scenarios(client):
    scenarios = client.get("/api/scenarios").json()["scenarios"]
    assert [scenario["id"] for scenario in scenarios] == SCENARIO_IDS
    assert all(scenario["title"] and scenario["description"] for scenario in scenarios)


def test_sweep_returns_both_race_maps_and_a_violating_call(client):
    response = client.post("/api/sweep", json={"scenario_id": REFUND})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"scenario_id", "naive", "guarded", "featured_trace"}
    assert body["scenario_id"] == REFUND
    assert body["naive"] == run_race_sweep(REFUND, "naive")
    assert body["guarded"] == run_race_sweep(REFUND, "guarded")


@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("channel_profile", CHANNEL_PROFILES)
def test_featured_trace_is_a_violating_cell_of_the_naive_map(client, scenario_id, channel_profile):
    body = client.post(
        "/api/sweep", json={"scenario_id": scenario_id, "channel_profile": channel_profile}
    ).json()
    trace = CallTrace.model_validate(body["featured_trace"])
    assert body["naive"]["channel_profile"] == body["guarded"]["channel_profile"] == channel_profile
    assert (trace.agent_mode, trace.channel_profile) == ("naive", channel_profile)
    assert trace.violations
    assert trace.waveform is not None
    cell = next(
        cell
        for cell in body["naive"]["cells"]
        if (cell["barge_in_offset_ms"], cell["tool_latency_ms"], cell["seed"])
        == (trace.barge_in_offset_ms, trace.tool_latency_ms, trace.seed)
    )
    assert cell["violation_ids"] == sorted({v.invariant_id for v in trace.violations})


def test_replay_returns_the_call_with_the_default_channel_and_seed(client):
    response = client.post("/api/replay", json=CALL)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"trace", "elevenlabs_frames", "wav_url"}
    trace = call()
    assert body["trace"] == trace.model_dump(mode="json")
    assert body["elevenlabs_frames"] == trace_to_elevenlabs_frames(trace)


def test_wav_url_returns_the_audio_of_that_call(client):
    changes = {"channel_profile": "cafe_babble_10db", "seed": 7, "agent_mode": "naive"}
    wav_url = client.post("/api/replay", json=CALL | changes).json()["wav_url"]
    assert urlsplit(wav_url).path == "/api/wav"
    assert parse_qs(urlsplit(wav_url).query)["seed"] == ["7"]
    response = client.get(wav_url)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"

    agent, caller, cut_sample = render_call_pcm(call(**changes))
    with wave.open(io.BytesIO(response.content)) as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (2, 16000, 2)
        stereo = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").reshape(-1, 2)
    np.testing.assert_allclose(stereo[:, 1] / 32767, caller, atol=1 / 32767)
    until_fade = cut_sample - 100
    np.testing.assert_allclose(stereo[:until_fade, 0] / 32767, agent[:until_fade], atol=1 / 32767)
    assert not stereo[cut_sample:, 0].any()


def test_mutants(client):
    assert client.get("/api/mutants").json() == run_mutant_kill_matrix()


def test_shrink(client):
    assert client.post("/api/shrink", json={"scenario_id": REFUND}).json() == shrink_failure(
        REFUND, 42
    )
    assert client.post("/api/shrink", json={"scenario_id": AUTH, "seed": 3}).json()["seed"] == 3


def test_protocol_verify(client):
    response = client.post("/api/elevenlabs/protocol-verify")
    assert response.status_code == 200
    assert response.json() == verify_protocol_fixtures()
    assert response.json()["verified"] is True


@pytest.mark.parametrize("path", ["/api/sweep", "/api/replay", "/api/shrink"])
def test_unknown_scenario_is_404(client, path):
    assert client.post(path, json=CALL | {"scenario_id": "nope"}).status_code == 404


def test_unknown_scenario_is_404_for_the_wav(client):
    assert client.get("/api/wav", params=CALL | {"scenario_id": "nope"}).status_code == 404


@pytest.mark.parametrize(
    "change",
    [
        {"agent_mode": "reckless"},
        {"channel_profile": "satellite"},
        {"barge_in_offset_ms": -1},
        {"barge_in_offset_ms": 10001},
        {"tool_latency_ms": -1},
        {"tool_latency_ms": 10001},
        {"seed": -1},
    ],
)
def test_bad_call_options_are_422(client, change):
    assert client.post("/api/replay", json=CALL | change).status_code == 422
    assert client.get("/api/wav", params=CALL | change).status_code == 422


def test_bad_sweep_and_shrink_options_are_422(client):
    sweep = {"scenario_id": REFUND, "channel_profile": "satellite"}
    assert client.post("/api/sweep", json=sweep).status_code == 422
    assert client.post("/api/shrink", json={"scenario_id": REFUND, "seed": -1}).status_code == 422


@pytest.mark.parametrize("edge", [0, 10000])
def test_the_limits_themselves_are_valid(client, edge):
    options = CALL | {"barge_in_offset_ms": edge, "tool_latency_ms": edge}
    assert client.post("/api/replay", json=options).status_code == 200
    assert client.get("/api/wav", params=options).status_code == 200


def _preflight(client, origin):
    return client.options(
        "/api/replay",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )


@pytest.mark.parametrize("origin", ["http://localhost:5183", "http://127.0.0.1:5183"])
def test_cors_allows_the_vite_dev_server(client, origin):
    preflight = _preflight(client, origin)
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    response = client.get("/api/health", headers={"Origin": origin})
    assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize(
    "origin", ["http://localhost:5173", "https://localhost:5183", "https://example.com", "null"]
)
def test_cors_allows_no_other_origin(client, origin):
    assert "access-control-allow-origin" not in _preflight(client, origin).headers
    response = client.get("/api/health", headers={"Origin": origin})
    assert "access-control-allow-origin" not in response.headers
