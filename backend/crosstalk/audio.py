"""Deterministic NumPy PCM pipeline: speech synthesis, channel impairments, VAD, stereo WAV.

PCM is mono float32 in [-1, 1]. Word times index the buffer directly: 0 ms is sample 0.
"""

import wave
import zlib
from pathlib import Path

import numpy as np

from crosstalk.models import WordSpan

# Active speech level. Babble 10 dB below it must peak under the VAD default threshold (0.08).
SPEECH_RMS = 0.125
FRAME_MS = 20
WORD_RAMP_MS = 12
CUT_FADE_MS = 4

# First three formant frequencies (Hz) per vowel.
FORMANTS_HZ = {
    "a": (730.0, 1090.0, 2440.0),
    "e": (530.0, 1840.0, 2480.0),
    "i": (270.0, 2290.0, 3010.0),
    "o": (570.0, 840.0, 2410.0),
    "u": (300.0, 870.0, 2240.0),
}
NEUTRAL_FORMANTS_HZ = (500.0, 1500.0, 2500.0)
FORMANT_GAIN = (1.0, 0.6, 0.3)
FORMANT_BANDWIDTH_HZ = (90.0, 120.0, 170.0)
SPEECH_BAND_HZ = 4000.0

BABBLE_BANDS_HZ = ((150, 500), (500, 1000), (1000, 2000), (2000, 3800))
BABBLE_BAND_GAIN = (1.0, 0.8, 0.6, 0.4)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _frame_rms(pcm: np.ndarray, frame: int) -> np.ndarray:
    """RMS of each whole frame; a trailing partial frame is ignored."""
    count = pcm.size // frame
    return np.sqrt(np.mean(np.square(pcm[: count * frame].reshape(count, frame)), axis=1))


def _to_pcm(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _voice_word(
    text: str, size: int, sample_rate: int, base_pitch_hz: float, rng: np.random.Generator
) -> np.ndarray:
    progress = np.arange(size) / size
    pitch = base_pitch_hz * rng.uniform(0.96, 1.04) * (1.04 - 0.08 * progress)
    phase = 2 * np.pi * np.cumsum(pitch) / sample_rate

    # Glide through the word's vowels, so different words sound (and look) different.
    targets = np.array(
        [FORMANTS_HZ[c] for c in text.lower() if c in FORMANTS_HZ] or [NEUTRAL_FORMANTS_HZ]
    )
    targets = targets * rng.uniform(0.97, 1.03, size=3)
    vowel_at = (np.arange(len(targets)) + 0.5) / len(targets)

    count = max(1, int(min(SPEECH_BAND_HZ, sample_rate / 2) // pitch.max()))
    harmonics = np.arange(1, count + 1)[:, None]
    gain = np.zeros((count, size))
    for k in range(3):
        formant = np.interp(progress, vowel_at, targets[:, k])
        offset = (harmonics * pitch - formant) / FORMANT_BANDWIDTH_HZ[k]
        gain += FORMANT_GAIN[k] / (1 + offset**2)
    start_phase = rng.uniform(0, 2 * np.pi, size=(count, 1))
    voiced = np.sum(gain * np.sin(harmonics * phase + start_phase), axis=0)

    ramp = max(1, min(WORD_RAMP_MS * sample_rate // 1000, size // 2))
    edge = np.minimum(np.arange(size), np.arange(size)[::-1])
    envelope = 0.5 - 0.5 * np.cos(np.pi * np.minimum(edge / ramp, 1.0))
    return envelope * voiced * SPEECH_RMS / _rms(voiced)


def synthesize_utterance_pcm(
    words: list[WordSpan],
    total_duration_ms: int,
    sample_rate: int = 16000,
    base_pitch_hz: float = 145.0,
    seed: int = 0,
) -> np.ndarray:
    """Voice each word over its span, clipped to the buffer; everything else is zero."""
    total = round(total_duration_ms * sample_rate / 1000)
    pcm = np.zeros(total)
    for index, word in enumerate(words):
        start = max(0, round(word.start_ms * sample_rate / 1000))
        end = min(total, round(word.end_ms * sample_rate / 1000))
        if end <= start:
            continue
        # crc32, not hash(): str hashes differ between processes.
        rng = np.random.default_rng([seed, index, zlib.crc32(word.text.encode())])
        pcm[start:end] += _voice_word(word.text, end - start, sample_rate, base_pitch_hz, rng)
    return _to_pcm(pcm)


def _mulaw_encode(pcm: np.ndarray) -> np.ndarray:
    """ITU-T G.711 mu-law: float PCM to 8-bit codes (sign, 3-bit segment, 4-bit step, inverted)."""
    linear = np.clip(np.round(pcm * 32768), -32768, 32767).astype(np.int32)
    # G.711 folds negatives by one's complement, not abs(): -1 pairs with 0.
    magnitude = np.minimum(np.where(linear < 0, -linear - 1, linear), 32635) + 132
    segment = np.frexp(magnitude)[1] - 8
    step = (magnitude >> (segment + 3)) & 0x0F
    sign = np.where(linear < 0, 0x80, 0)
    return (~(sign | (segment << 4) | step) & 0xFF).astype(np.uint8)


def _mulaw_decode(codes: np.ndarray) -> np.ndarray:
    bits = ~codes.astype(np.int32) & 0xFF
    magnitude = ((((bits & 0x0F) << 3) + 132) << ((bits >> 4) & 0x07)) - 132
    return np.where(bits & 0x80, -magnitude, magnitude) / 32768


def _pstn(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    factor, remainder = divmod(sample_rate, 8000)
    if factor < 1 or remainder:
        raise ValueError(f"pstn_8khz_mulaw needs a multiple of 8000 Hz, got {sample_rate}")
    if factor > 1:
        # Windowed-sinc low-pass at the 3.4 kHz telephone band edge, before decimating.
        reach = 32 * factor
        taps = np.arange(-reach, reach + 1)
        kernel = np.sinc(2 * 3400 / sample_rate * taps) * np.hamming(taps.size)
        # "full" then trim: "same" returns the kernel's length when the signal is shorter.
        pcm = np.convolve(pcm, kernel / kernel.sum(), "full")[reach : reach + pcm.size]
    narrow = _mulaw_decode(_mulaw_encode(pcm[::factor]))
    return np.interp(np.arange(pcm.size), np.arange(narrow.size) * factor, narrow)


def _babble(size: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS babble: noise bands, each swelling at its own syllable rate."""
    length = max(size, sample_rate)
    seconds = np.arange(length) / sample_rate
    spectrum = np.fft.rfft(rng.standard_normal(length))
    hz = np.fft.rfftfreq(length, 1 / sample_rate)
    babble = np.zeros(length)
    for (low, high), gain in zip(BABBLE_BANDS_HZ, BABBLE_BAND_GAIN, strict=True):
        band = np.fft.irfft(np.where((hz >= low) & (hz < high), spectrum, 0), length)
        swell = 1 + 0.4 * np.sin(2 * np.pi * (rng.uniform(2.5, 6.0) * seconds + rng.uniform()))
        babble += gain * swell * band / _rms(band)
    babble = babble[:size]
    return babble / _rms(babble)


def _active_speech_rms(pcm: np.ndarray, sample_rate: int) -> float:
    """RMS over frames within 20 dB of the loudest; SPEECH_RMS if there is no speech."""
    starts = np.arange(0, pcm.size, FRAME_MS * sample_rate // 1000)
    energy = np.add.reduceat(np.square(pcm), starts)
    # The last frame may be short, so weigh each frame by its own length.
    sizes = np.diff(starts, append=pcm.size)
    levels = np.sqrt(energy / sizes)
    if levels.max() < 1e-4:
        return SPEECH_RMS
    active = levels >= 0.1 * levels.max()
    return float(np.sqrt(energy[active].sum() / sizes[active].sum()))


def _drop_packets(pcm: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Zero bursts of 1-4 consecutive 20 ms frames."""
    frame = FRAME_MS * sample_rate // 1000
    index = np.arange(-(-pcm.size // frame))
    starts = rng.random(index.size) < 0.04
    lengths = rng.integers(1, 5, size=index.size)
    burst_end = np.maximum.accumulate(np.where(starts, index + lengths, 0))
    return np.where(np.repeat(index < burst_end, frame)[: pcm.size], 0.0, pcm)


def apply_channel_profile(
    pcm: np.ndarray, profile: str, seed: int, sample_rate: int = 16000
) -> np.ndarray:
    """Return a new, same-length buffer carrying the profile's impairment."""
    if profile not in ("clean", "pstn_8khz_mulaw", "cafe_babble_10db", "packet_burst_loss"):
        raise ValueError(f"unknown channel profile {profile!r}")
    x = np.clip(np.asarray(pcm, dtype=np.float64), -1.0, 1.0)
    if x.size:
        rng = np.random.default_rng(seed)
        if profile == "pstn_8khz_mulaw":
            x = _pstn(x, sample_rate)
        elif profile == "cafe_babble_10db":
            noise_rms = _active_speech_rms(x, sample_rate) * 10 ** (-10 / 20)
            x = x + noise_rms * _babble(x.size, sample_rate, rng)
        elif profile == "packet_burst_loss":
            x = _drop_packets(x, sample_rate, rng)
    return _to_pcm(x)


def detect_vad_barge_in_ms(
    caller_pcm: np.ndarray,
    sample_rate: int = 16000,
    frame_ms: int = 20,
    threshold_rms: float = 0.08,
    consecutive_frames: int = 2,
) -> int | None:
    """Start of the first run of `consecutive_frames` loud frames, or None."""
    if consecutive_frames < 1:
        raise ValueError(f"consecutive_frames must be at least 1, got {consecutive_frames}")
    pcm = np.asarray(caller_pcm, dtype=np.float64)
    loud = _frame_rms(pcm, frame_ms * sample_rate // 1000) >= threshold_rms
    if loud.size < consecutive_frames:
        return None
    runs = np.lib.stride_tricks.sliding_window_view(loud, consecutive_frames).all(axis=1)
    return int(np.argmax(runs)) * frame_ms if runs.any() else None


def export_stereo_call_wav(
    path: str | Path,
    agent_sent_pcm: np.ndarray,
    caller_pcm: np.ndarray,
    cut_sample: int | None,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, np.ndarray]:
    """Write left = agent audio as heard, right = caller; return both, padded to equal length.

    The fade ends at `cut_sample`, so nothing at or after the cut is audible.
    """
    length = max(len(agent_sent_pcm), len(caller_pcm))
    heard, caller = np.zeros(length, np.float32), np.zeros(length, np.float32)
    heard[: len(agent_sent_pcm)] = _to_pcm(agent_sent_pcm)
    caller[: len(caller_pcm)] = _to_pcm(caller_pcm)

    if cut_sample is not None and cut_sample < len(agent_sent_pcm):
        cut = max(0, cut_sample)
        fade = min(cut, CUT_FADE_MS * sample_rate // 1000)
        heard[cut - fade : cut] *= np.linspace(1, 0, fade + 1, dtype=np.float32)[1:]
        heard[cut:] = 0.0

    stereo = np.round(np.column_stack((heard, caller)) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(stereo.tobytes())
    return heard, caller


def downsample_peaks(pcm: np.ndarray, bins: int = 120) -> list[float]:
    """Peak |sample| per bin, relative to full scale so separate channels stay comparable."""
    magnitude = np.clip(np.abs(np.asarray(pcm, dtype=np.float64)), 0.0, 1.0)
    if not magnitude.size:
        return [0.0] * bins
    # With fewer samples than bins, starts repeat and reduceat holds the sample.
    starts = np.arange(bins) * magnitude.size // bins
    return np.round(np.maximum.reduceat(magnitude, starts), 4).tolist()
