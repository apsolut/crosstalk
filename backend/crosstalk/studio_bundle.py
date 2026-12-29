"""Offline data of the Studio: `python -m crosstalk.studio_bundle` writes it from the simulator.

Waveforms and audio data stay out of the JSON: they come from floating-point audio and could differ
between machines. Static `.wav` files for all 5 CX scenarios are content-addressed (`cx-<hash>.wav`)
into `frontend/public/fallback/` so static deployments (Cloudflare Workers Static Assets) play real
ElevenLabs `eleven_v4` audio across every CX use case.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from crosstalk.agents import simulate_call
from crosstalk.audio import export_stereo_call_wav
from crosstalk.elevenlabs_adapter import trace_to_elevenlabs_frames
from crosstalk.lifecycle import build_lifecycle_audio, simulate_lifecycle
from crosstalk.models import CallTrace
from crosstalk.mutants import run_mutant_kill_matrix
from crosstalk.scenarios import get_scenarios
from crosstalk.server import scenarios
from crosstalk.sweep import run_race_sweep
from crosstalk.voice_bank import build_conversation_audio

_FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
BUNDLE_PATH = _FRONTEND / "src" / "data" / "fallback.json"
WAV_PATH = _FRONTEND / "public" / "fallback" / "call.wav"
WAV_URL = "/fallback/call.wav"

AGENT_MODES = ("naive", "guarded")
REPLAY_SCENARIO = "haper-refund-bargein"
HOMOPHONE_SCENARIO = "haper-number-homophone"
SLIDER_OFFSETS_MS = range(300, 2401, 25)


class _Table:
    """Distinct items, each written once. Replays share most events and frames."""

    def __init__(self) -> None:
        self.items: list[Any] = []
        self._indices: dict[str, int] = {}

    def index(self, item: Any) -> int:
        key = json.dumps(item, sort_keys=True)
        if key not in self._indices:
            self._indices[key] = len(self.items)
            self.items.append(item)
        return self._indices[key]


def _pcm_digest(agent_pcm: np.ndarray, caller_pcm: np.ndarray) -> str:
    n = max(agent_pcm.size, caller_pcm.size)
    a = np.zeros(n, dtype=np.float32)
    c = np.zeros(n, dtype=np.float32)
    a[: agent_pcm.size] = agent_pcm
    c[: caller_pcm.size] = caller_pcm
    q_a = np.clip(np.round(a * 32767.0), -32768, 32767).astype("<i2")
    q_c = np.clip(np.round(c * 32767.0), -32768, 32767).astype("<i2")
    h = hashlib.sha256()
    h.update(q_a.tobytes())
    h.update(q_c.tobytes())
    return h.hexdigest()[:12]


def build_bundle(fallback_dir: Path | None = None) -> dict[str, Any]:
    """API answers for all 5 CX scenarios (`clean` + `pstn_8khz_mulaw` for homophone).

    `replays` keeps short `mode:offset:latency:seed` keys for `haper-refund-bargein` (`clean`)
    and `scenario_id:channel_profile:mode:offset:latency:seed` keys for all other scenario/channel
    pairs. Every 6x6 Race Map cell across all 5 CX scenarios gets a content-addressed `.wav` URL.
    """
    all_scenarios = get_scenarios()
    sweeps = {
        scenario.scenario_id: {
            mode: run_race_sweep(scenario.scenario_id, mode) for mode in AGENT_MODES
        }
        for scenario in all_scenarios
    }
    pstn_sweeps = {
        HOMOPHONE_SCENARIO: {
            mode: run_race_sweep(HOMOPHONE_SCENARIO, mode, channel_profile="pstn_8khz_mulaw")
            for mode in AGENT_MODES
        }
    }

    cells = sweeps[REPLAY_SCENARIO]["naive"]["cells"]
    first = next(cell for cell in cells if cell["outcome"] == "violation")
    latency, seed = first["tool_latency_ms"], first["seed"]
    featured = {
        "scenario_id": REPLAY_SCENARIO,
        "channel_profile": "clean",
        "barge_in_offset_ms": first["barge_in_offset_ms"],
        "tool_latency_ms": latency,
        "seed": seed,
    }
    featured_naive_key = f"naive:{featured['barge_in_offset_ms']}:{latency}:{seed}"

    written_digests: set[str] = set()
    replays: dict[str, dict[str, Any]] = {}

    def add_replay(
        key: str,
        scenario_id: str,
        channel_profile: str,
        mode: str,
        offset_ms: int,
        latency_ms: int,
        call_seed: int,
        with_wav: bool,
    ) -> None:
        trace = _simulate(scenario_id, channel_profile, mode, offset_ms, latency_ms, call_seed)
        wav_url: str | None = None
        if with_wav:
            if key == featured_naive_key:
                wav_url = WAV_URL
                if fallback_dir is not None:
                    agent_pcm, caller_pcm, _ = build_conversation_audio(trace)
                    export_stereo_call_wav(fallback_dir / "call.wav", agent_pcm, caller_pcm, None)
            else:
                agent_pcm, caller_pcm, _ = build_conversation_audio(trace)
                digest = _pcm_digest(agent_pcm, caller_pcm)
                wav_name = f"cx-{digest}.wav"
                wav_url = f"/fallback/{wav_name}"
                if fallback_dir is not None and digest not in written_digests:
                    export_stereo_call_wav(fallback_dir / wav_name, agent_pcm, caller_pcm, None)
                    written_digests.add(digest)

        frames = trace_to_elevenlabs_frames(trace)
        for frame in frames:
            if frame["type"] == "audio":
                frame["audio_event"]["audio_base_64"] = ""
        replays[key] = {
            "trace": trace.model_dump(mode="json"),
            "elevenlabs_frames": frames,
            "wav_url": wav_url,
        }

    # 1. Featured scenario (haper-refund-bargein, clean): 36 grid cells (with WAV) + slider sub-steps
    grid_coords = {(c["barge_in_offset_ms"], c["tool_latency_ms"], c["seed"]) for c in cells}
    slider_coords = [
        (offset, latency, seed)
        for offset in SLIDER_OFFSETS_MS
        if (offset, latency, seed) not in grid_coords
    ]
    for mode in AGENT_MODES:
        for offset_ms, latency_ms, call_seed in sorted(grid_coords):
            add_replay(
                f"{mode}:{offset_ms}:{latency_ms}:{call_seed}",
                REPLAY_SCENARIO,
                "clean",
                mode,
                offset_ms,
                latency_ms,
                call_seed,
                with_wav=True,
            )
        for offset_ms, latency_ms, call_seed in slider_coords:
            add_replay(
                f"{mode}:{offset_ms}:{latency_ms}:{call_seed}",
                REPLAY_SCENARIO,
                "clean",
                mode,
                offset_ms,
                latency_ms,
                call_seed,
                with_wav=False,
            )

    # 2. Remaining 4 CX scenarios on `clean` + `haper-number-homophone` on `pstn_8khz_mulaw`
    extra_targets = [
        *((s.scenario_id, "clean") for s in all_scenarios if s.scenario_id != REPLAY_SCENARIO),
        (HOMOPHONE_SCENARIO, "pstn_8khz_mulaw"),
    ]
    for scenario_id, channel_profile in extra_targets:
        sw = (
            pstn_sweeps[scenario_id]["naive"]["cells"]
            if channel_profile == "pstn_8khz_mulaw"
            else sweeps[scenario_id]["naive"]["cells"]
        )
        for mode in AGENT_MODES:
            for c in sw:
                offset_ms, latency_ms, call_seed = (
                    c["barge_in_offset_ms"],
                    c["tool_latency_ms"],
                    c["seed"],
                )
                key = f"{scenario_id}:{channel_profile}:{mode}:{offset_ms}:{latency_ms}:{call_seed}"
                add_replay(
                    key,
                    scenario_id,
                    channel_profile,
                    mode,
                    offset_ms,
                    latency_ms,
                    call_seed,
                    with_wav=True,
                )

    events, frames = _Table(), _Table()
    for replay in replays.values():
        trace_dict = replay["trace"]
        trace_dict["events"] = [events.index(event) for event in trace_dict["events"]]
        replay["elevenlabs_frames"] = [frames.index(f) for f in replay["elevenlabs_frames"]]

    return {
        **scenarios(),
        "sweeps": sweeps,
        "pstn_sweeps": pstn_sweeps,
        "mutants": run_mutant_kill_matrix(),
        "featured": featured,
        "slider": {
            "tool_latency_ms": latency,
            "seed": seed,
            "step_ms": SLIDER_OFFSETS_MS.step,
        },
        "events": events.items,
        "frames": frames.items,
        "replays": replays,
    }


def _simulate(
    scenario_id: str,
    channel_profile: str,
    mode: str,
    offset_ms: int,
    latency_ms: int,
    seed: int,
) -> CallTrace:
    return simulate_call(
        scenario_id,
        mode,  # type: ignore[arg-type]
        seed=seed,
        barge_in_offset_ms=offset_ms,
        tool_latency_ms=latency_ms,
        channel_profile=channel_profile,  # type: ignore[arg-type]
        include_waveform=False,
    )


def _export_lifecycle_wav(
    path: Path,
    scenario_id: str,
    mode: str,
    callback_delay_sec: int = 600,
    human_revoke: bool = False,
) -> None:
    lc_trace = simulate_lifecycle(
        scenario_id,
        mode,  # type: ignore[arg-type]
        callback_delay_sec=callback_delay_sec,
        human_revoke=human_revoke,
    )
    agent_pcm, caller_pcm, _ = build_lifecycle_audio(lc_trace)
    export_stereo_call_wav(path, agent_pcm, caller_pcm, None)


def main() -> None:
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    WAV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fallback_dir = WAV_PATH.parent

    # Clean old content-addressed or superseded static WAVs before regenerating
    for stale in (
        *fallback_dir.glob("cx-*.wav"),
        fallback_dir / "call-guarded.wav",
        fallback_dir / "call-late-naive.wav",
        fallback_dir / "call-late-guarded.wav",
    ):
        if stale.is_file():
            stale.unlink()

    bundle = build_bundle(fallback_dir=fallback_dir)
    text = json.dumps(bundle, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    BUNDLE_PATH.write_text(text + "\n", encoding="utf-8", newline="\n")

    # Ensure WAV_PATH matches when test_studio_bundle monkeypatches WAV_PATH to custom file name
    if WAV_PATH.name != "call.wav" and (fallback_dir / "call.wav").is_file():
        (fallback_dir / "call.wav").replace(WAV_PATH)

    _export_lifecycle_wav(fallback_dir / "lc-mind-naive.wav", "lc-call-end-mind-change", "naive")
    _export_lifecycle_wav(fallback_dir / "lc-mind-guarded.wav", "lc-call-end-mind-change", "guarded")
    _export_lifecycle_wav(
        fallback_dir / "lc-spoof-naive.wav", "lc-spoofed-callback-and-human-revoke", "naive", 360
    )
    _export_lifecycle_wav(
        fallback_dir / "lc-spoof-guarded.wav", "lc-spoofed-callback-and-human-revoke", "guarded", 360
    )
    _export_lifecycle_wav(fallback_dir / "lc-grace-naive.wav", "lc-callback-10min-grace", "naive", 600)
    _export_lifecycle_wav(
        fallback_dir / "lc-grace-guarded-voided.wav", "lc-callback-10min-grace", "guarded", 600
    )
    _export_lifecycle_wav(
        fallback_dir / "lc-grace-guarded-expired.wav", "lc-callback-10min-grace", "guarded", 1080
    )
    wav_count = len(list(fallback_dir.glob("*.wav")))
    print(
        f"{BUNDLE_PATH}: {BUNDLE_PATH.stat().st_size} bytes, "
        f"{len(bundle['replays'])} replays, {wav_count} static WAV files"
    )


if __name__ == "__main__":
    main()
