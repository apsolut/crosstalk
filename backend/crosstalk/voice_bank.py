"""Real human neural voice bank (ElevenLabs eleven_v4) for Crosstalk.

Provides two rendering modes:
1. `render_utterance_with_voice_bank`: maps a single turn onto the simulator's compressed virtual
   clock (`WordSpan(start_ms, end_ms)`) via continuous pitch-preserving WSOLA for deterministic
   virtual-clock waveform/protocol fixtures.
2. `build_conversation_audio`: renders the complete multi-turn phone conversation (including the
   caller's opening request, sample-accurate word-boundary barge-in truncation, caller barge-in or
   consent, and all follow-up agent turns) at 100% natural `1.0x` ElevenLabs human speaking speed,
   along with turn-by-turn audio<->virtual-clock synchronization metadata for the Studio player.
"""

from __future__ import annotations

import json
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from crosstalk.audio import apply_channel_profile, downsample_peaks, synthesize_utterance_pcm
from crosstalk.models import CallTrace, HeardSegment, SaidSegment, WordSpan
from crosstalk.scenarios import get_scenario

ASSETS_DIR = Path(__file__).resolve().parent / "voice_assets"
SAMPLE_RATE = 16000
SAMPLES_PER_MS = 16


@lru_cache(maxsize=1)
def _load_manifest() -> dict[str, dict[str, Any]]:
    manifest_path = ASSETS_DIR / "manifest.json"
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def _load_wav_float32(filename: str) -> np.ndarray:
    wav_path = ASSETS_DIR / filename
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    pcm_i16 = np.frombuffer(frames, dtype="<i2")
    pcm = pcm_i16.astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    if peak > 1e-4:
        pcm = pcm * (0.72 / peak)
    return pcm


def _trim_outer_silence(pcm: np.ndarray, pad_ms: int = 35) -> np.ndarray:
    """Trim leading/trailing dead air while preserving natural breath attack and decay."""
    if pcm.size == 0:
        return pcm
    frame = 160  # 10 ms
    n_frames = pcm.size // frame
    if n_frames < 3:
        return pcm
    rms = np.sqrt(np.mean(pcm[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    active = np.flatnonzero(rms > 0.012)
    if active.size == 0:
        return pcm
    pad = pad_ms * SAMPLES_PER_MS
    start = max(0, int(active[0]) * frame - pad)
    end = min(pcm.size, int(active[-1] + 1) * frame + pad)
    return pcm[start:end].copy()


def _fade_edges(pcm: np.ndarray, fade_in_ms: int = 4, fade_out_ms: int = 6) -> np.ndarray:
    out = pcm.copy()
    fi = min(fade_in_ms * SAMPLES_PER_MS, out.size // 3)
    fo = min(fade_out_ms * SAMPLES_PER_MS, out.size // 3)
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return out


def _natural_clip_for_text(role: Literal["agent", "caller"], text: str, seed: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Load natural 1.0x PCM and word spans from `manifest.json` (with deterministic fallback)."""
    entry = _load_manifest().get(f"{role}:{text}")
    if entry is not None and entry.get("wav"):
        pcm = _load_wav_float32(entry["wav"])
        return pcm, list(entry.get("words") or [])
    # Fallback for synthetic unit-test strings outside the 4 enterprise scenarios
    cursor = 0
    spans: list[WordSpan] = []
    words_meta: list[dict[str, Any]] = []
    for tok in text.split():
        dur = 140 + 55 * len(tok)
        spans.append(WordSpan(text=tok, start_ms=cursor, end_ms=cursor + dur))
        words_meta.append({"text": tok, "start_ms": cursor, "end_ms": cursor + dur})
        cursor += dur + 40
    pitch = 145.0 if role == "agent" else 205.0
    pcm = synthesize_utterance_pcm(spans, max(cursor, 200), base_pitch_hz=pitch, seed=seed)
    return pcm, words_meta


def _slice_agent_natural_turn(
    said_turn: SaidSegment,
    heard_turn: HeardSegment,
    seed: int,
) -> np.ndarray:
    """Return natural 1.0x agent audio, cut cleanly at the exact `heard_text` word boundary."""
    pcm, src_words = _natural_clip_for_text("agent", said_turn.text, seed=seed)
    if not heard_turn.interrupted:
        return _fade_edges(_trim_outer_silence(pcm, pad_ms=40), fade_in_ms=4, fade_out_ms=8)

    n_heard = sum(1 for w in said_turn.words if w.end_ms <= heard_turn.played_end_ms)
    if not src_words:
        ratio = max(0.05, min(1.0, heard_turn.samples_heard / max(1, heard_turn.samples_sent)))
        cut_samples = max(1, int(round(pcm.size * ratio)))
        return _fade_edges(pcm[:cut_samples], fade_in_ms=4, fade_out_ms=8)

    if n_heard <= 0:
        w0 = said_turn.words[0]
        frac = (heard_turn.played_end_ms - w0.start_ms) / max(1, w0.end_ms - w0.start_ms)
        frac = max(0.15, min(0.75, frac))
        sw0 = src_words[0]
        cut_ms = sw0["start_ms"] + frac * max(40, sw0["end_ms"] - sw0["start_ms"])
    elif n_heard >= len(src_words):
        cut_ms = src_words[-1]["end_ms"] + 30
    else:
        last_heard = src_words[n_heard - 1]
        next_unheard = src_words[n_heard]
        gap_ms = max(0, next_unheard["start_ms"] - last_heard["end_ms"])
        # Stop cleanly inside the inter-word gap so 100% of `heard_text` is clear and 0% of
        # `truncated_text` leaks into the audio.
        tail_ms = min(35, gap_ms // 2) if gap_ms > 10 else 10
        cut_ms = last_heard["end_ms"] + tail_ms

    cut_sample = max(320, min(pcm.size, int(round(cut_ms * SAMPLES_PER_MS))))
    # Trim any leading dead air before word 0 while keeping exact cut end
    lead_ms = max(0, src_words[0]["start_ms"] - 25)
    lead_sample = max(0, min(cut_sample - 160, int(round(lead_ms * SAMPLES_PER_MS))))
    return _fade_edges(pcm[lead_sample:cut_sample], fade_in_ms=4, fade_out_ms=8)


def build_conversation_audio(
    trace: CallTrace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build natural-speed (1.0x) full-conversation stereo buffers and turn sync metadata.

    Left channel  = Agent (Isabella, ElevenLabs eleven_v4), cut at exact `heard_text` boundary on barge-in.
    Right channel = Caller (Chris, ElevenLabs eleven_v4), impaired by `trace.channel_profile`.
    """
    scenario = get_scenario(trace.scenario_id)

    # First user_transcript with empty `words` is what ASR heard from the opening caller request.
    opening_asr: str | None = None
    later_caller_events: list[tuple[int, str, int, int]] = []
    for event in trace.events:
        if event.event_type != "user_transcript":
            continue
        text = str(event.payload.get("user_transcript") or "").strip()
        raw_words = event.payload.get("words") or []
        if not raw_words:
            if opening_asr is None:
                opening_asr = text
        else:
            w_spans = [WordSpan.model_validate(w) for w in raw_words]
            later_caller_events.append((w_spans[0].start_ms, text, w_spans[0].start_ms, w_spans[-1].end_ms))

    # Build chronological conversation plan: opening caller request first, then interleaved turns.
    plan: list[dict[str, Any]] = [
        {
            "speaker": "caller",
            "spoken_text": scenario.request,
            "unheard_text": "",
            "asr_note": (
                opening_asr if opening_asr and opening_asr != scenario.request else None
            ),
            "interrupted": False,
            "virtual_start_ms": 0,
            "virtual_end_ms": trace.said[0].start_ms if trace.said else 100,
            "said": None,
            "heard": None,
        }
    ]

    timeline_items: list[tuple[int, int, dict[str, Any]]] = []
    heard_by_id = {h.turn_id: h for h in trace.heard}
    for idx, said_turn in enumerate(trace.said):
        heard_turn = heard_by_id[said_turn.turn_id]
        timeline_items.append(
            (
                said_turn.start_ms,
                0,
                {
                    "speaker": "agent",
                    "spoken_text": heard_turn.heard_text,
                    "unheard_text": heard_turn.truncated_text if heard_turn.interrupted else "",
                    "asr_note": None,
                    "interrupted": heard_turn.interrupted,
                    "virtual_start_ms": said_turn.start_ms,
                    "virtual_end_ms": heard_turn.played_end_ms,
                    "said": said_turn,
                    "heard": heard_turn,
                },
            )
        )
    for c_start, c_text, v_start, v_end in later_caller_events:
        timeline_items.append(
            (
                c_start,
                1,
                {
                    "speaker": "caller",
                    "spoken_text": c_text,
                    "unheard_text": "",
                    "asr_note": None,
                    "interrupted": False,
                    "virtual_start_ms": v_start,
                    "virtual_end_ms": v_end,
                    "said": None,
                    "heard": None,
                },
            )
        )

    timeline_items.sort(key=lambda item: (item[0], item[1]))
    plan.extend(item[2] for item in timeline_items)

    # Render each turn at 1.0x natural speed and compute exact sample offsets.
    rendered_pieces: list[tuple[dict[str, Any], np.ndarray, int, int]] = []
    cursor_samples = int(80 * SAMPLES_PER_MS)  # 80 ms gentle lead-in
    first_cut_audio_ms: int | None = None
    prev_was_interrupted_agent = False

    for turn_index, item in enumerate(plan):
        if item["speaker"] == "agent":
            clip = _slice_agent_natural_turn(
                item["said"], item["heard"], seed=trace.seed + turn_index
            )
        else:
            raw_caller, _ = _natural_clip_for_text(
                "caller", item["spoken_text"], seed=trace.seed + turn_index
            )
            trimmed = _fade_edges(_trim_outer_silence(raw_caller, pad_ms=35), fade_in_ms=4, fade_out_ms=8)
            clip = apply_channel_profile(trimmed, trace.channel_profile, trace.seed + turn_index)
            clip = _fade_edges(clip, fade_in_ms=4, fade_out_ms=6)

        if turn_index > 0:
            if prev_was_interrupted_agent and item["speaker"] == "caller":
                # Real full-duplex barge-in: caller jumps right in with slight 35 ms overlap!
                overlap = min(int(35 * SAMPLES_PER_MS), cursor_samples)
                start_sample = cursor_samples - overlap
            else:
                start_sample = cursor_samples + int(260 * SAMPLES_PER_MS)
        else:
            start_sample = cursor_samples

        end_sample = start_sample + clip.size
        rendered_pieces.append((item, clip, start_sample, end_sample))

        if item["speaker"] == "agent" and item["interrupted"] and first_cut_audio_ms is None:
            first_cut_audio_ms = round(end_sample / SAMPLES_PER_MS)

        cursor_samples = end_sample
        prev_was_interrupted_agent = bool(item["speaker"] == "agent" and item["interrupted"])

    total_samples = cursor_samples + int(140 * SAMPLES_PER_MS)
    agent_buf = np.zeros(total_samples, dtype=np.float32)
    caller_buf = np.zeros(total_samples, dtype=np.float32)
    turns_meta: list[dict[str, Any]] = []

    for idx, (item, clip, s0, s1) in enumerate(rendered_pieces):
        if item["speaker"] == "agent":
            agent_buf[s0:s1] += clip
        else:
            caller_buf[s0:s1] += clip
        turns_meta.append(
            {
                "index": idx,
                "speaker": item["speaker"],
                "spoken_text": item["spoken_text"],
                "unheard_text": item["unheard_text"],
                "asr_note": item["asr_note"],
                "interrupted": item["interrupted"],
                "audio_start_ms": round(s0 / SAMPLES_PER_MS),
                "audio_end_ms": round(s1 / SAMPLES_PER_MS),
                "virtual_start_ms": item["virtual_start_ms"],
                "virtual_end_ms": item["virtual_end_ms"],
            }
        )

    agent_buf = np.clip(agent_buf, -1.0, 1.0)
    caller_buf = np.clip(caller_buf, -1.0, 1.0)
    combined_env = np.maximum(np.abs(agent_buf), np.abs(caller_buf) * 0.9)
    meta = {
        "duration_ms": round(total_samples / SAMPLES_PER_MS),
        "cut_audio_ms": first_cut_audio_ms,
        "peaks": downsample_peaks(combined_env, bins=56),
        "turns": turns_meta,
    }
    return agent_buf, caller_buf, meta


def _compact_pauses(segment: np.ndarray, max_pause_ms: int = 28) -> np.ndarray:
    """Shorten internal silent pauses (> max_pause_ms) so time-fitting trims air, not speech."""
    frame = 160  # 10 ms @ 16 kHz
    max_silent_frames = max(1, max_pause_ms // 10)
    if segment.size < frame * (max_silent_frames + 2):
        return segment
    kept: list[np.ndarray] = []
    silent_run = 0
    for pos in range(0, segment.size, frame):
        chunk = segment[pos : pos + frame]
        rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        if rms < 0.018:
            silent_run += 1
            if silent_run <= max_silent_frames:
                kept.append(chunk)
        else:
            silent_run = 0
            kept.append(chunk)
    return np.concatenate(kept) if kept else segment


def _piecewise_wsola(
    src: np.ndarray,
    src_knots_samples: np.ndarray,
    dst_knots_samples: np.ndarray,
    out_len: int,
) -> np.ndarray:
    """Continuous pitch-preserving WSOLA time-warping from `src` onto `out_len` samples."""
    if out_len <= 0 or src.size == 0:
        return np.zeros(max(out_len, 0), dtype=np.float32)

    win_len = 384  # 24 ms @ 16 kHz (> 2 glottal periods for male & female speech)
    hop_out = 192  # 12 ms (50% overlap -> exact COLA with Hann window)
    search = 96    # +-6 ms glottal phase-lock search radius

    if out_len <= win_len:
        idx = np.linspace(
            float(src_knots_samples[0]),
            float(min(src_knots_samples[-1], src.size - 1)),
            out_len,
        )
        out = np.interp(idx, np.arange(src.size, dtype=np.float64), src).astype(np.float32)
        return out

    window = np.hanning(win_len).astype(np.float32)
    padded_out_len = out_len + win_len
    out = np.zeros(padded_out_len, dtype=np.float32)
    norm = np.zeros(padded_out_len, dtype=np.float32)

    def get_src_frame(start_idx: int) -> np.ndarray:
        if start_idx >= 0 and start_idx + win_len <= src.size:
            return src[start_idx : start_idx + win_len]
        frame = np.zeros(win_len, dtype=np.float32)
        s0 = max(0, start_idx)
        s1 = min(src.size, start_idx + win_len)
        if s1 > s0:
            frame[s0 - start_idx : s1 - start_idx] = src[s0:s1]
        return frame

    prev_src_pos: int | None = None
    prev_hop_in = hop_out

    for out_pos in range(0, out_len, hop_out):
        target_center = float(np.interp(out_pos, dst_knots_samples, src_knots_samples))
        desired_start = int(round(target_center))

        if prev_src_pos is None:
            best_start = max(0, min(src.size - win_len, desired_start))
        else:
            natural_pred = prev_src_pos + prev_hop_in
            ref = get_src_frame(natural_pred)
            ref_energy = float(np.dot(ref, ref))

            lo = max(0, desired_start - search)
            hi = min(max(0, src.size - win_len), desired_start + search)
            if hi <= lo or ref_energy < 1e-6:
                best_start = max(0, min(max(0, src.size - win_len), desired_start))
            else:
                region = src[lo : hi + win_len]
                n_cand = hi - lo + 1
                strides = (region.strides[0], region.strides[0])
                cand_matrix = np.lib.stride_tricks.as_strided(
                    region, shape=(n_cand, win_len), strides=strides
                )
                dots = cand_matrix @ ref
                cand_energies = np.einsum("ij,ij->i", cand_matrix, cand_matrix)
                denom = np.sqrt(cand_energies * ref_energy) + 1e-8
                best_offset = int(np.argmax(dots / denom))
                best_start = lo + best_offset

        if prev_src_pos is not None:
            prev_hop_in = max(32, min(win_len, best_start - prev_src_pos))
        prev_src_pos = best_start

        grain = get_src_frame(best_start) * window
        out[out_pos : out_pos + win_len] += grain
        norm[out_pos : out_pos + win_len] += window

    result = out[:out_len]
    valid_norm = norm[:out_len]
    mask = valid_norm > 1e-4
    result[mask] /= valid_norm[mask]

    fade = min(4 * SAMPLES_PER_MS, out_len // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        result[:fade] *= ramp
        result[-fade:] *= ramp[::-1]

    peak = float(np.max(np.abs(result))) if result.size else 0.0
    if peak > 1e-4:
        result = result * (0.72 / peak)
    return np.clip(result, -1.0, 1.0).astype(np.float32)


def render_utterance_with_voice_bank(
    role: Literal["agent", "caller"],
    words: list[WordSpan],
    total_duration_ms: int,
    fallback_pitch_hz: float,
    seed: int = 0,
) -> np.ndarray:
    """Render `words` into a `total_duration_ms` 16 kHz float32 buffer using neural voice assets.

    Falls back cleanly to `synthesize_utterance_pcm` for arbitrary unit-test phrases not present in
    the pre-rendered voice manifest.
    """
    total_samples = max(0, total_duration_ms * SAMPLES_PER_MS)
    if not words or total_samples == 0:
        return np.zeros(total_samples, dtype=np.float32)

    text = " ".join(w.text for w in words)
    entry = _load_manifest().get(f"{role}:{text}")
    if entry is None or not entry.get("words"):
        return synthesize_utterance_pcm(
            words, total_duration_ms, base_pitch_hz=fallback_pitch_hz, seed=seed
        )

    src_pcm = _load_wav_float32(entry["wav"])
    src_words: list[dict[str, Any]] = entry["words"]

    utt_start_ms = words[0].start_ms
    utt_end_ms = words[-1].end_ms
    dst_start_sample = max(0, utt_start_ms * SAMPLES_PER_MS)
    dst_end_sample = min(total_samples, utt_end_ms * SAMPLES_PER_MS)
    out_span_samples = dst_end_sample - dst_start_sample
    if out_span_samples <= 0:
        return np.zeros(total_samples, dtype=np.float32)

    src_first_sample = max(0, int((src_words[0]["start_ms"] - 12) * SAMPLES_PER_MS))
    src_last_sample = min(src_pcm.size, int((src_words[-1]["end_ms"] + 35) * SAMPLES_PER_MS))

    if role == "agent" and len(src_words) == len(words):
        compacted_parts: list[np.ndarray] = []
        src_knots = [0]
        dst_knots = [0]
        for idx in range(len(words)):
            s0 = src_first_sample if idx == 0 else int(src_words[idx]["start_ms"] * SAMPLES_PER_MS)
            s1 = (
                src_last_sample
                if idx == len(words) - 1
                else int(src_words[idx + 1]["start_ms"] * SAMPLES_PER_MS)
            )
            s0 = max(0, min(src_pcm.size - 1, s0))
            s1 = max(s0 + 1, min(src_pcm.size, s1))
            piece = _compact_pauses(src_pcm[s0:s1], max_pause_ms=20)
            compacted_parts.append(piece)
            if idx + 1 < len(words):
                src_knots.append(src_knots[-1] + piece.size)
                d_sample = max(
                    dst_knots[-1] + 1, (words[idx + 1].start_ms - utt_start_ms) * SAMPLES_PER_MS
                )
                dst_knots.append(min(d_sample, max(dst_knots[-1] + 1, out_span_samples - 1)))
        src_work = np.concatenate(compacted_parts)
        src_knots.append(max(src_knots[-1] + 1, src_work.size))
        dst_knots.append(max(dst_knots[-1] + 1, out_span_samples))
        total_src = float(src_knots[-1])
        for k in range(1, len(dst_knots) - 1):
            natural_d = (src_knots[k] / total_src) * out_span_samples
            blended = int(round(0.35 * dst_knots[k] + 0.65 * natural_d))
            dst_knots[k] = max(dst_knots[k - 1] + 1, min(out_span_samples - (len(dst_knots) - k), blended))
    else:
        src_work = _compact_pauses(src_pcm[src_first_sample:src_last_sample], max_pause_ms=45)
        src_knots = [0, max(1, src_work.size)]
        dst_knots = [0, out_span_samples]

    warped = _piecewise_wsola(
        src_work,
        np.array(src_knots, dtype=np.float64),
        np.array(dst_knots, dtype=np.float64),
        out_span_samples,
    )

    full = np.zeros(total_samples, dtype=np.float32)
    full[dst_start_sample:dst_end_sample] = warped
    return full
