"""HTTP API of the Studio: `uvicorn crosstalk.server:app --port 8787`.

Endpoints are plain `def`, so FastAPI runs them in worker threads: they compute for a while, and
`verify_protocol_fixtures` starts its own event loop.
"""

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlencode

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from crosstalk import __version__
from crosstalk.agents import CHANNEL_PROFILES, render_call_pcm, simulate_call
from crosstalk.audio import export_stereo_call_wav
from crosstalk.elevenlabs_adapter import (
    probe_live_elevenlabs_agent,
    trace_to_elevenlabs_frames,
    verify_protocol_fixtures,
)
from crosstalk.lifecycle import (
    build_lifecycle_audio,
    get_lifecycle_scenario,
    get_lifecycle_scenarios,
    run_lifecycle_mutant_matrix,
    simulate_lifecycle,
)
from crosstalk.models import CallTrace
from crosstalk.mutants import run_mutant_kill_matrix
from crosstalk.scenarios import get_scenario, get_scenarios
from crosstalk.shrink import shrink_failure
from crosstalk.sweep import run_race_sweep
from crosstalk.voice_bank import build_conversation_audio

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

app = FastAPI(title="Crosstalk", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5183", "http://127.0.0.1:5183"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

ChannelProfile = Literal[*CHANNEL_PROFILES]
Milliseconds = Annotated[int, Field(ge=0, le=10_000)]
Seed = Annotated[int, Field(ge=0)]  # NumPy takes no negative seed


class SweepRequest(BaseModel):
    scenario_id: str
    channel_profile: ChannelProfile = "clean"


class CallRequest(BaseModel):
    scenario_id: str
    agent_mode: Literal["naive", "guarded"]
    barge_in_offset_ms: Milliseconds
    tool_latency_ms: Milliseconds
    channel_profile: ChannelProfile = "clean"
    seed: Seed = 42


class ShrinkRequest(BaseModel):
    scenario_id: str
    seed: Seed = 42


def _require_scenario(scenario_id: str) -> None:
    try:
        get_scenario(scenario_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error


def _simulate(call: CallRequest, include_waveform: bool) -> CallTrace:
    _require_scenario(call.scenario_id)
    return simulate_call(**call.model_dump(), include_waveform=include_waveform)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "clock_note": "virtual_configured",
        "postgres_configured": bool(os.environ.get("CROSSTALK_POSTGRES_URL")),
    }


@app.get("/api/scenarios")
def scenarios() -> dict[str, Any]:
    return {
        "scenarios": [
            {
                "id": scenario.scenario_id,
                "title": scenario.title,
                "description": scenario.description,
            }
            for scenario in get_scenarios()
        ]
    }


@app.post("/api/sweep")
def sweep(request: SweepRequest) -> dict[str, Any]:
    """`featured_trace` is the first violating cell of the naive map."""
    _require_scenario(request.scenario_id)
    naive, guarded = (
        run_race_sweep(request.scenario_id, mode, channel_profile=request.channel_profile)
        for mode in ("naive", "guarded")
    )
    cell = next(cell for cell in naive["cells"] if cell["outcome"] == "violation")
    featured = simulate_call(
        request.scenario_id,
        "naive",
        seed=cell["seed"],
        barge_in_offset_ms=cell["barge_in_offset_ms"],
        tool_latency_ms=cell["tool_latency_ms"],
        channel_profile=request.channel_profile,
    )
    return {
        "scenario_id": request.scenario_id,
        "naive": naive,
        "guarded": guarded,
        "featured_trace": featured,
    }


@app.post("/api/replay")
def replay(call: CallRequest) -> dict[str, Any]:
    trace = _simulate(call, include_waveform=True)
    return {
        "trace": trace,
        "elevenlabs_frames": trace_to_elevenlabs_frames(trace),
        "wav_url": f"/api/wav?{urlencode({**call.model_dump(), 'v': 'eleven_v4'})}",
    }


@app.get("/api/wav", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def wav(
    call: Annotated[CallRequest, Query()],
    mode: Literal["virtual", "conversation"] = "virtual",
) -> Response:
    """Left is the agent as heard, right is the caller on the line.

    `mode=virtual` returns the turn-1 virtual-clock window matching `render_call_pcm`.
    `mode=conversation` returns the full natural-speed (`1.0x`) multi-turn phone conversation.
    """
    trace = _simulate(call, include_waveform=False)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "call.wav"
        if mode == "conversation":
            agent_pcm, caller_pcm, _ = build_conversation_audio(trace)
            export_stereo_call_wav(path, agent_pcm, caller_pcm, None)
        else:
            export_stereo_call_wav(path, *render_call_pcm(trace))
        return Response(
            path.read_bytes(),
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )


@app.get("/api/call-script")
def call_script(call: Annotated[CallRequest, Query()]) -> dict[str, Any]:
    """Turn-by-turn natural-speed audio timestamps and virtual-clock anchors for Studio playback."""
    trace = _simulate(call, include_waveform=False)
    _, _, meta = build_conversation_audio(trace)
    return meta


@app.get("/api/mutants")
def mutants() -> dict[str, Any]:
    return run_mutant_kill_matrix()


@app.post("/api/shrink")
def shrink(request: ShrinkRequest) -> dict[str, Any]:
    _require_scenario(request.scenario_id)
    return shrink_failure(request.scenario_id, request.seed)


@app.post("/api/elevenlabs/protocol-verify")
def protocol_verify() -> dict[str, Any]:
    return verify_protocol_fixtures()


class LiveProbeRequest(BaseModel):
    agent_id: str = Field(min_length=1, max_length=128)


@app.post("/api/elevenlabs/live-probe")
def elevenlabs_live_probe(request: LiveProbeRequest) -> dict[str, Any]:
    return probe_live_elevenlabs_agent(request.agent_id)


class LifecycleRequest(BaseModel):
    scenario_id: str = "lc-callback-10min-grace"
    callback_delay_sec: Annotated[int, Field(ge=10, le=3600)] = 600
    human_revoke: bool = False


def _require_lifecycle_scenario(scenario_id: str) -> None:
    try:
        get_lifecycle_scenario(scenario_id)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error


@app.get("/api/lifecycle/scenarios")
def lifecycle_scenarios() -> dict[str, Any]:
    return {
        "scenarios": [item.model_dump() for item in get_lifecycle_scenarios()],
    }


@app.get("/api/lifecycle/mutants")
def lifecycle_mutants() -> dict[str, Any]:
    return run_lifecycle_mutant_matrix()


@app.post("/api/lifecycle/simulate")
def lifecycle_simulate(request: LifecycleRequest) -> dict[str, Any]:
    _require_lifecycle_scenario(request.scenario_id)
    results: dict[str, Any] = {}
    for mode in ("naive", "guarded"):
        trace = simulate_lifecycle(
            request.scenario_id,
            mode,  # type: ignore[arg-type]
            callback_delay_sec=request.callback_delay_sec,
            human_revoke=request.human_revoke,
        )
        _, _, audio_meta = build_lifecycle_audio(trace)
        query = urlencode(
            {
                "scenario_id": request.scenario_id,
                "agent_mode": mode,
                "callback_delay_sec": request.callback_delay_sec,
                "human_revoke": int(request.human_revoke),
                "v": "eleven_v4_lc",
            }
        )
        results[mode] = {
            "trace": trace.model_dump(mode="json"),
            "audio": audio_meta,
            "wav_url": f"/api/lifecycle/wav?{query}",
        }
    return results


@app.get(
    "/api/lifecycle/wav",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {}}}},
)
def lifecycle_wav(
    scenario_id: str = "lc-callback-10min-grace",
    agent_mode: Literal["naive", "guarded"] = "naive",
    callback_delay_sec: Annotated[int, Field(ge=10, le=3600)] = 600,
    human_revoke: int = 0,
) -> Response:
    _require_lifecycle_scenario(scenario_id)
    trace = simulate_lifecycle(
        scenario_id,
        agent_mode,
        callback_delay_sec=callback_delay_sec,
        human_revoke=bool(human_revoke),
    )
    agent_pcm, caller_pcm, _ = build_lifecycle_audio(trace)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "lifecycle_call.wav"
        export_stereo_call_wav(path, agent_pcm, caller_pcm, None)
        return Response(
            path.read_bytes(),
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )


@app.websocket("/api/ws/convai-sim")
async def ws_convai_sim(
    websocket: WebSocket,
    scenario_id: str = "haper-refund-bargein",
    agent_mode: Literal["naive", "guarded"] = "naive",
    barge_in_offset_ms: int = 1050,
    tool_latency_ms: int = 450,
    channel_profile: ChannelProfile = "clean",
    seed: int = 42,
) -> None:
    """Streams a simulated call frame-by-frame in ElevenLabs ConvAI WebSocket wire format."""
    try:
        get_scenario(scenario_id)
    except ValueError:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    trace = simulate_call(
        scenario_id=scenario_id,
        agent_mode=agent_mode,
        barge_in_offset_ms=barge_in_offset_ms,
        tool_latency_ms=tool_latency_ms,
        channel_profile=channel_profile,
        seed=seed,
        include_waveform=False,
    )
    try:
        for frame in trace_to_elevenlabs_frames(trace):
            await websocket.send_json(frame)
        await websocket.close()
    except WebSocketDisconnect:
        return
