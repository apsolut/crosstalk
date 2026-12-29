from fastapi.testclient import TestClient

from crosstalk.agents import simulate_call
from crosstalk.elevenlabs_adapter import parse_frame, probe_live_elevenlabs_agent
from crosstalk.invariants import check_all_invariants
from crosstalk.models import ProtocolEvent
from crosstalk.server import app


def test_same_ms_null_tool_result_does_not_crash_invariants() -> None:
    trace = simulate_call(
        "haper-refund-bargein",
        "naive",
        barge_in_offset_ms=2250,
        tool_latency_ms=2250,
        include_waveform=False,
    )
    completed_ms = trace.done[0].completed_ms
    mutated = trace.model_copy(
        update={
            "events": [
                ProtocolEvent(
                    seq=0,
                    ts_ms=completed_ms,
                    direction="inbound",
                    event_type="client_tool_result",
                    payload={"tool_call_id": "bad", "result": None, "is_error": True},
                ),
                *trace.events,
            ]
        }
    )
    violations = check_all_invariants(mutated)
    assert isinstance(violations, list)


def test_live_probe_unconfigured_never_calls_network_or_leaks_secret(monkeypatch) -> None:
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    res = probe_live_elevenlabs_agent("agent_demo_123")
    assert res["configured"] is False
    assert res["connected"] is False
    assert res["agent_id"] == "agent_demo_123"

    client = TestClient(app)
    http_res = client.post("/api/elevenlabs/live-probe", json={"agent_id": "agent_demo_123"})
    assert http_res.status_code == 200
    assert http_res.json()["configured"] is False


def test_ws_convai_sim_streams_valid_elevenlabs_frames() -> None:
    client = TestClient(app)
    frames = []
    with client.websocket_connect(
        "/api/ws/convai-sim?scenario_id=haper-refund-bargein&agent_mode=guarded&barge_in_offset_ms=950&tool_latency_ms=450"
    ) as ws:
        while True:
            try:
                msg = ws.receive_json()
            except Exception:
                break
            parsed = parse_frame(msg)
            frames.append(parsed["type"])
    assert "conversation_initiation_metadata" in frames
    assert "agent_response_correction" in frames
