"""Translate simulated calls to ElevenLabs Conversational AI WebSocket messages.

The shapes and the fixture conversation are written from the public docs. They are not recordings
of a live call.
"""

import asyncio
import base64
import json
import logging
from typing import Any

import numpy as np
from websockets.asyncio.client import ClientConnection, connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from crosstalk.agents import SAMPLES_PER_MS, render_call_pcm
from crosstalk.models import CallTrace

logger = logging.getLogger(__name__)

EXCHANGE_TIMEOUT_S = 5.0

# Message type -> (key that wraps the fields, or None, and the JSON type of each field).
_SHAPES: dict[str, tuple[str | None, dict[str, type]]] = {
    "conversation_initiation_metadata": (
        "conversation_initiation_metadata_event",
        {
            "conversation_id": str,
            "agent_output_audio_format": str,
            "user_input_audio_format": str,
        },
    ),
    "audio": ("audio_event", {"audio_base_64": str, "event_id": int}),
    "user_transcript": ("user_transcription_event", {"user_transcript": str}),
    "agent_response": ("agent_response_event", {"agent_response": str}),
    "agent_response_correction": (
        "agent_response_correction_event",
        {"original_agent_response": str, "corrected_agent_response": str},
    ),
    "interruption": ("interruption_event", {"event_id": int}),
    "ping": ("ping_event", {"event_id": int, "ping_ms": int}),
    "client_tool_call": (
        "client_tool_call",
        {"tool_name": str, "tool_call_id": str, "parameters": dict},
    ),
    "pong": (None, {"event_id": int}),
    "client_tool_result": (None, {"tool_call_id": str, "result": object, "is_error": bool}),
}
_USER_AUDIO = "user_audio_chunk"  # the one message without a `type`


def trace_to_elevenlabs_frames(trace: CallTrace) -> list[dict[str, Any]]:
    """The call's messages in time order, without the simulator's extra payload fields.

    Trace `audio` events hold no samples, and `render_call_pcm` renders the first readback only.
    So the first turn's frame carries that audio in full, as sent, and the frames of later turns
    have an empty `audio_base_64`. A turn's number is its audio `event_id`.

    A tool result whose ack was lost is included: the client did send it.
    """
    audio = {turn.turn_id: "" for turn in trace.said}
    event_ids = {turn.turn_id: number for number, turn in enumerate(trace.said, start=1)}
    readback = trace.said[0]
    pcm = render_call_pcm(trace)[0]
    pcm = pcm[readback.start_ms * SAMPLES_PER_MS : readback.end_ms * SAMPLES_PER_MS]
    audio[readback.turn_id] = base64.b64encode(
        np.round(pcm * 32767).astype("<i2").tobytes()
    ).decode("ascii")

    frames = []
    for event in sorted(trace.events, key=lambda event: (event.ts_ms, event.seq)):
        values = event.payload
        if event.event_type in ("audio", "interruption"):
            turn_id = values["turn_id"]
            values = {"audio_base_64": audio[turn_id], "event_id": event_ids[turn_id]}
        wrapper, fields = _SHAPES[event.event_type]
        body = {name: values[name] for name in fields}
        frames.append({"type": event.event_type, **({wrapper: body} if wrapper else body)})
    return frames


def parse_frame(frame: Any) -> dict[str, Any]:
    """Return `{"type": ..., **fields}` without the wrapper; `ValueError` if it is malformed.

    A `user_audio_chunk` message gets that name as its type.
    """
    if not isinstance(frame, dict):
        raise ValueError(f"a message must be an object, got {type(frame).__name__}")
    if "type" not in frame and _USER_AUDIO in frame:
        name, body, fields = _USER_AUDIO, frame, {_USER_AUDIO: str}
    else:
        name = frame.get("type")
        if not isinstance(name, str) or name not in _SHAPES:
            raise ValueError(f"unknown message type {name!r}")
        wrapper, fields = _SHAPES[name]
        body = frame if wrapper is None else frame.get(wrapper)
        if not isinstance(body, dict):
            raise ValueError(f"{name}: missing object {wrapper!r}")
    for field, expected in fields.items():
        if field not in body:
            raise ValueError(f"{name}: missing field {field!r}")
        # Not isinstance(): a bool is an int in Python, but not in JSON.
        if expected is not object and type(body[field]) is not expected:
            raise ValueError(f"{name}: field {field!r} must be {expected.__name__}")
    return {"type": name, **{field: body[field] for field in fields}}


_ORIGINAL = "I will refund fifty euros to invoice B-14 right now"
_HEARD = "I will refund fifty"
_SILENCE = base64.b64encode(bytes(640)).decode("ascii")  # 20 ms

# Who sends each message, in order.
FIXTURE_CONVERSATION: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "platform",
        {
            "type": "conversation_initiation_metadata",
            "conversation_initiation_metadata_event": {
                "conversation_id": "conv-fixture-1",
                "agent_output_audio_format": "pcm_16000",
                "user_input_audio_format": "pcm_16000",
            },
        },
    ),
    ("client", {"user_audio_chunk": _SILENCE}),
    (
        "platform",
        {
            "type": "user_transcript",
            "user_transcription_event": {
                "user_transcript": "I would like fifty euros back on invoice B-14."
            },
        },
    ),
    ("platform", {"type": "ping", "ping_event": {"event_id": 1, "ping_ms": 40}}),
    ("client", {"type": "pong", "event_id": 1}),
    ("platform", {"type": "agent_response", "agent_response_event": {"agent_response": _ORIGINAL}}),
    ("platform", {"type": "audio", "audio_event": {"audio_base_64": _SILENCE, "event_id": 2}}),
    (
        "platform",
        {
            "type": "client_tool_call",
            "client_tool_call": {
                "tool_name": "issue_refund",
                "tool_call_id": "call-fixture-1",
                "parameters": {"invoice_id": "INV-2026-B14", "amount_eur": 50.0},
            },
        },
    ),
    ("client", {"user_audio_chunk": _SILENCE}),
    ("platform", {"type": "interruption", "interruption_event": {"event_id": 2}}),
    (
        "platform",
        {
            "type": "user_transcript",
            "user_transcription_event": {"user_transcript": "Wait, stop! Cancel that!"},
        },
    ),
    (
        "client",
        {
            "type": "client_tool_result",
            "tool_call_id": "call-fixture-1",
            "result": {"status": "aborted"},
            "is_error": False,
        },
    ),
    (
        "platform",
        {
            "type": "agent_response_correction",
            "agent_response_correction_event": {
                "original_agent_response": _ORIGINAL,
                "corrected_agent_response": _HEARD,
            },
        },
    ),
)

# A client answer -> the platform message it answers and the id it must repeat.
_ANSWERS = {"pong": ("ping", "event_id"), "client_tool_result": ("client_tool_call", "tool_call_id")}


def verify_protocol_fixtures() -> dict[str, Any]:
    """Play the fixture conversation over a real WebSocket on 127.0.0.1 and check each message.

    The client compares the ids of its answers with what it received, so a fixture answer that does
    not match its ping or tool call fails too. Must not be called from a running event loop.
    """
    conversation = FIXTURE_CONVERSATION
    checked: list[dict[str, Any]] = []
    try:
        asyncio.run(asyncio.wait_for(_exchange(conversation, checked), EXCHANGE_TIMEOUT_S))
    except (ValueError, ConnectionClosed, TimeoutError) as error:
        logger.warning("ElevenLabs fixture message %d failed: %r", len(checked) + 1, error)
    return {
        "verified": len(checked) == len(conversation),
        "frames_tested": len(checked),
        "supported_events": [*_SHAPES, _USER_AUDIO],
    }


async def _exchange(
    conversation: tuple[tuple[str, dict[str, Any]], ...], checked: list[dict[str, Any]]
) -> None:
    """Append each message that arrived as sent to `checked`; raise at the first that did not."""

    async def receive(ws: ClientConnection | ServerConnection, sent: dict[str, Any]) -> dict:
        frame = json.loads(await ws.recv())
        parsed = parse_frame(frame)
        if frame != sent:
            raise ValueError(f"expected {sent}, got {frame}")
        checked.append(frame)
        return parsed

    failure: list[ValueError] = []

    async def platform(ws: ServerConnection) -> None:
        try:
            for sender, frame in conversation:
                if sender == "platform":
                    await ws.send(json.dumps(frame))
                else:
                    await receive(ws, frame)
        except ValueError as error:
            failure.append(error)
        except ConnectionClosed:
            pass  # The client rejected a message and reports why.

    async with serve(platform, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        # proxy=None: a system proxy must not see, or break, a loopback connection.
        async with connect(f"ws://127.0.0.1:{port}", proxy=None) as ws:
            received: dict[str, dict[str, Any]] = {}
            try:
                for sender, frame in conversation:
                    if sender == "platform":
                        parsed = await receive(ws, frame)
                        received[parsed["type"]] = parsed
                    else:
                        await ws.send(json.dumps(_answer(frame, received)))
                await ws.wait_closed()
            except ConnectionClosed:
                if not failure:
                    raise
    if failure:
        raise failure[0]


def _answer(frame: dict[str, Any], received: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return the client's fixture message unchanged, once it is valid and fits what it answers."""
    parsed = parse_frame(frame)
    if parsed["type"] in _ANSWERS:
        question, id_field = _ANSWERS[parsed["type"]]
        if question not in received:
            raise ValueError(f"{parsed['type']} without a {question}")
        if parsed[id_field] != received[question][id_field]:
            raise ValueError(f"{parsed['type']} does not repeat the {id_field} of the {question}")
    return frame


def probe_live_elevenlabs_agent(
    agent_id: str,
    api_key: str | None = None,
    ws_base_url: str = "wss://api.elevenlabs.io/v1/convai/conversation",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Opt-in live probe against ElevenLabs Conversational AI WebSocket endpoint.

    Reads `ELEVENLABS_API_KEY` on the server side when `api_key` is omitted and never exposes
    the secret in returned payloads. When no key is configured, returns a clean structured
    skip status without making network calls.
    """
    import os
    from urllib.parse import quote

    clean_agent = agent_id.strip()
    if not clean_agent:
        raise ValueError("agent_id must be non-empty")

    resolved_key = api_key if api_key is not None else os.environ.get("ELEVENLABS_API_KEY")
    if not resolved_key:
        return {
            "configured": False,
            "connected": False,
            "agent_id": clean_agent,
            "reason": "ELEVENLABS_API_KEY is not set on the server; running deterministic local mode.",
        }

    url = f"{ws_base_url}?agent_id={quote(clean_agent)}"

    async def _probe() -> dict[str, Any]:
        async with connect(
            url,
            additional_headers={"xi-api-key": resolved_key},
            open_timeout=timeout_s,
            close_timeout=2.0,
        ) as ws:
            await ws.send(json.dumps({"type": "conversation_initiation_client_data"}))
            raw = await asyncio.wait_for(ws.recv(), timeout=timeout_s)
            first = json.loads(raw)
            parsed = parse_frame(first)
            return {
                "configured": True,
                "connected": True,
                "agent_id": clean_agent,
                "initial_event_type": parsed["type"],
            }

    try:
        return asyncio.run(_probe())
    except Exception as error:  # noqa: BLE001 — live network probe reports transport/auth status cleanly
        return {
            "configured": True,
            "connected": False,
            "agent_id": clean_agent,
            "reason": type(error).__name__,
        }
