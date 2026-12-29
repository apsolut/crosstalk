import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from crosstalk.audio import (
    apply_channel_profile,
    detect_vad_barge_in_ms,
    downsample_peaks,
    export_stereo_call_wav,
    synthesize_utterance_pcm,
)
from crosstalk.models import WordSpan

SR = 16000
MS = SR // 1000
PROFILES = ["clean", "pstn_8khz_mulaw", "cafe_babble_10db", "packet_burst_loss"]
WORDS = [
    WordSpan(text="refund", start_ms=500, end_ms=850),
    WordSpan(text="fifty", start_ms=950, end_ms=1250, critical=True),
    WordSpan(text="50", start_ms=1400, end_ms=1600),
]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def tone(hz: float, ms: int = 500, amplitude: float = 0.5) -> np.ndarray:
    return (amplitude * np.sin(2 * np.pi * hz * np.arange(ms * MS) / SR)).astype(np.float32)


@pytest.fixture(scope="module")
def speech() -> np.ndarray:
    return synthesize_utterance_pcm(WORDS, 2000)


# --- synthesizer ---


def test_synth_format_and_word_timing(speech: np.ndarray) -> None:
    assert speech.dtype == np.float32
    assert speech.shape == (2000 * MS,)
    assert 0.3 < np.abs(speech).max() < 1.0

    silent = np.ones(speech.size, dtype=bool)
    for word in WORDS:
        span = slice(word.start_ms * MS, word.end_ms * MS)
        silent[span] = False
        assert rms(speech[span]) > 0.08
    assert np.abs(speech[silent]).max() < 1e-4


def test_synth_word_edges_are_smooth(speech: np.ndarray) -> None:
    for word in WORDS:
        body = np.abs(speech[word.start_ms * MS : word.end_ms * MS])
        assert body[:16].max() < 0.1 * body.max()
        assert body[-16:].max() < 0.1 * body.max()


@pytest.mark.parametrize("pitch", [110.0, 145.0, 220.0])
def test_synth_is_pitched_with_harmonics_and_formants(pitch: float) -> None:
    pcm = synthesize_utterance_pcm(
        [WordSpan(text="a", start_ms=0, end_ms=400)], 400, base_pitch_hz=pitch
    )
    mid = pcm[100 * MS : 300 * MS].astype(np.float64)
    corr = np.correlate(mid, mid, "full")[mid.size - 1 :]
    lags = np.arange(SR // 400, SR // 70)
    assert SR / lags[np.argmax(corr[lags])] == pytest.approx(pitch, rel=0.12)

    power = np.abs(np.fft.rfft(mid)) ** 2
    hz = np.fft.rfftfreq(mid.size, 1 / SR)
    # "a" has its first formant near 730 Hz: more energy there than at the pitch itself.
    assert power[(hz > 500) & (hz < 950)].sum() > power[hz < 300].sum()


def test_synth_depends_on_seed_and_text_only(speech: np.ndarray) -> None:
    assert np.array_equal(speech, synthesize_utterance_pcm(WORDS, 2000, seed=0))
    assert not np.array_equal(speech, synthesize_utterance_pcm(WORDS, 2000, seed=1))
    other = [w.model_copy(update={"text": "cancel"}) for w in WORDS]
    assert not np.array_equal(speech, synthesize_utterance_pcm(other, 2000))


def test_audio_is_identical_across_processes() -> None:
    script = (
        "import hashlib\n"
        "from crosstalk.audio import *\n"
        "from crosstalk.models import WordSpan\n"
        "p = synthesize_utterance_pcm([WordSpan(text='refund', start_ms=0, end_ms=300)], 400, seed=3)\n"
        "h = hashlib.sha256(p.tobytes())\n"
        "for c in ('pstn_8khz_mulaw', 'cafe_babble_10db', 'packet_burst_loss'):\n"
        "    h.update(apply_channel_profile(p, c, 3).tobytes())\n"
        "print(h.hexdigest())\n"
    )
    backend = Path(__file__).resolve().parents[1]
    runs = {
        subprocess.run(
            [sys.executable, "-c", script], cwd=backend, capture_output=True, text=True, check=True
        ).stdout
        for _ in range(2)
    }
    assert len(runs) == 1


def test_synth_edge_spans() -> None:
    assert not synthesize_utterance_pcm([], 100).any()
    assert synthesize_utterance_pcm([], 0).shape == (0,)
    pcm = synthesize_utterance_pcm(
        [
            WordSpan(text="over", start_ms=50, end_ms=300),
            WordSpan(text="past", start_ms=300, end_ms=400),
            WordSpan(text="empty", start_ms=20, end_ms=20),
        ],
        100,
    )
    assert pcm.shape == (100 * MS,)
    assert not pcm[: 50 * MS].any()
    assert pcm[50 * MS :].any()


def test_synth_honours_sample_rate() -> None:
    pcm = synthesize_utterance_pcm(WORDS, 2000, sample_rate=8000)
    assert pcm.shape == (16000,)
    assert not pcm[: 500 * 8].any()
    assert rms(pcm[500 * 8 : 850 * 8]) > 0.08


# --- channel profiles ---


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("size", [0, 1, 2, 319, 32000, 31999])
def test_profiles_keep_shape_range_and_input(speech: np.ndarray, profile: str, size: int) -> None:
    pcm = speech[:size].copy()
    before = pcm.copy()
    out = apply_channel_profile(pcm, profile, 7)
    assert out.dtype == np.float32
    assert out.shape == pcm.shape
    assert np.isfinite(out).all()
    assert np.abs(out).max(initial=0) <= 1.0
    assert np.array_equal(pcm, before)
    assert not np.shares_memory(out, pcm)
    assert np.array_equal(out, apply_channel_profile(pcm, profile, 7))


def test_unknown_profile_is_rejected(speech: np.ndarray) -> None:
    with pytest.raises(ValueError, match="gsm"):
        apply_channel_profile(speech, "gsm", 0)


def test_clean_only_clamps(speech: np.ndarray) -> None:
    assert np.array_equal(apply_channel_profile(speech, "clean", 0), speech)
    loud = np.array([-3.0, 0.25, 3.0])
    assert apply_channel_profile(loud, "clean", 0).tolist() == [-1.0, 0.25, 1.0]


def test_pstn_samples_are_g711_mulaw_levels(speech: np.ndarray) -> None:
    # G.711 decoder outputs on the 16-bit scale: 8 segments of 16 steps, both signs.
    levels = {((2 * m + 33) << (e + 2)) - 132 for e in range(8) for m in range(16)}
    assert max(levels) == 32124
    out = apply_channel_profile(speech, "pstn_8khz_mulaw", 0)
    codes = np.round(out[::2].astype(np.float64) * 32768)
    assert np.array_equal(codes / 32768, out[::2])
    assert set(np.abs(codes).astype(int).tolist()) <= levels
    assert len(np.unique(codes)) > 60


def test_pstn_quantizes_dc_like_g711() -> None:
    # (16-bit linear in, G.711 decoded value out); mid-signal, away from filter edges.
    cases = [(0, 0), (1000, 988), (-1000, -988), (10000, 9852), (32767, 32124), (-32768, -32124)]
    # 1020 opens a new step; G.711 takes the one's complement of negatives, so theirs is -1021.
    cases += [(1019, 988), (1020, 1052), (-1020, -988), (-1021, -1052)]
    for linear, decoded in cases:
        out = apply_channel_profile(np.full(4000, linear / 32768), "pstn_8khz_mulaw", 0)
        assert round(float(out[2000]) * 32768) == decoded, linear


def test_pstn_negative_steps_mirror_positive_ones_complement() -> None:
    # At 8 kHz there is no resampling, so every 16-bit input reaches the codec unfiltered.
    linear = np.arange(32768)
    positive = apply_channel_profile(linear / 32768, "pstn_8khz_mulaw", 0, sample_rate=8000)
    negative = apply_channel_profile((-linear - 1) / 32768, "pstn_8khz_mulaw", 0, sample_rate=8000)
    assert np.array_equal(negative, -positive)


def test_pstn_upsample_is_linear(speech: np.ndarray) -> None:
    out = apply_channel_profile(speech, "pstn_8khz_mulaw", 0)
    np.testing.assert_allclose(out[1:-1:2], (out[:-2:2] + out[2::2]) / 2, atol=1e-6)


def test_pstn_passes_voice_band_and_does_not_alias() -> None:
    voice = tone(1000)
    assert rms(apply_channel_profile(voice, "pstn_8khz_mulaw", 0)) == pytest.approx(
        rms(voice), rel=0.1
    )
    # Naive decimation would fold 6 kHz to 2 kHz at close to full level.
    high = tone(6000)
    assert rms(apply_channel_profile(high, "pstn_8khz_mulaw", 0)[800:-800]) < 0.02 * rms(high)


def test_pstn_rejects_rates_that_do_not_decimate_to_8khz() -> None:
    with pytest.raises(ValueError, match="22050"):
        apply_channel_profile(np.zeros(100), "pstn_8khz_mulaw", 0, sample_rate=22050)


def test_babble_is_10db_below_active_speech(speech: np.ndarray) -> None:
    active = np.concatenate([speech[w.start_ms * MS : w.end_ms * MS] for w in WORDS])
    for seed in range(5):
        noise = apply_channel_profile(speech, "cafe_babble_10db", seed) - speech
        assert 20 * np.log10(rms(active) / rms(noise)) == pytest.approx(10, abs=0.7)


def babble_snr_db(pcm: np.ndarray, first_active_ms: int, seed: int) -> float:
    noise = apply_channel_profile(pcm, "cafe_babble_10db", seed).astype(np.float64) - pcm
    return 20 * np.log10(rms(pcm[first_active_ms * MS :]) / rms(noise))


@pytest.mark.parametrize("total_ms", [205, 219, 220, 230, 239])
def test_babble_snr_holds_when_the_buffer_ends_mid_frame(total_ms: int) -> None:
    pcm = synthesize_utterance_pcm(
        [WordSpan(text="stop", start_ms=200, end_ms=500)], total_ms, seed=8
    )
    assert babble_snr_db(pcm, 200, 13) == pytest.approx(10, abs=0.1)


@pytest.mark.parametrize("amplitude", [0.02, 0.5])
def test_babble_snr_holds_for_a_tone_only_in_the_final_partial_frame(amplitude: float) -> None:
    pcm = np.concatenate([np.zeros(200 * MS, np.float32), tone(1000, 15, amplitude)])
    assert babble_snr_db(pcm, 200, 13) == pytest.approx(10, abs=0.1)


def test_babble_is_seeded_modulated_and_broadband() -> None:
    silence = np.zeros(4 * SR, dtype=np.float32)
    noise = apply_channel_profile(silence, "cafe_babble_10db", 1)
    assert not np.array_equal(noise, apply_channel_profile(silence, "cafe_babble_10db", 2))
    assert 0.01 < rms(noise) < 0.08

    frames = np.sqrt(np.mean(noise.reshape(-1, 1600) ** 2, axis=1))
    assert frames.std() / frames.mean() > 0.08

    power = np.abs(np.fft.rfft(noise)) ** 2
    hz = np.fft.rfftfreq(noise.size, 1 / SR)
    for lo, hi in [(200, 600), (600, 1500), (1500, 3500)]:
        assert power[(hz >= lo) & (hz < hi)].sum() > 0.03 * power.sum()
    assert power[hz > 5000].sum() < 0.01 * power.sum()


def test_packet_loss_drops_whole_20ms_frames_in_bursts() -> None:
    pcm = np.full(60 * SR, 0.5, dtype=np.float32)
    out = apply_channel_profile(pcm, "packet_burst_loss", 4)
    frames = out.reshape(-1, 20 * MS)
    lost = (frames == 0).all(axis=1)
    assert (lost | (frames == 0.5).all(axis=1)).all()
    assert 0.03 < lost.mean() < 0.25
    # Bursty: a frame after a lost one is far likelier to be lost than average.
    assert lost[1:][lost[:-1]].mean() > 2 * lost.mean()
    assert not np.array_equal(out, apply_channel_profile(pcm, "packet_burst_loss", 5))


# --- VAD ---


def test_vad_finds_onset_through_every_channel(speech: np.ndarray) -> None:
    for profile in PROFILES[:3]:
        for seed in range(20):
            onset = detect_vad_barge_in_ms(apply_channel_profile(speech, profile, seed))
            assert type(onset) is int
            assert 480 <= onset <= 540, (profile, seed)


def test_vad_survives_packet_loss(speech: np.ndarray) -> None:
    for seed in range(20):
        onset = detect_vad_barge_in_ms(apply_channel_profile(speech, "packet_burst_loss", seed))
        assert onset is not None and 480 <= onset <= 1600


def test_vad_ignores_silence_noise_and_clicks() -> None:
    assert detect_vad_barge_in_ms(np.zeros(0)) is None
    assert detect_vad_barge_in_ms(np.zeros(SR)) is None
    noise = np.random.default_rng(0).normal(0, 0.03, 10 * SR)
    assert detect_vad_barge_in_ms(noise) is None
    silence = np.zeros(10 * SR, dtype=np.float32)
    for seed in range(20):
        babble = apply_channel_profile(silence, "cafe_babble_10db", seed)
        assert detect_vad_barge_in_ms(babble) is None
    noise[3200:3520] = 0.9
    assert detect_vad_barge_in_ms(noise) is None


def test_vad_parameters() -> None:
    pcm = np.zeros(SR)
    pcm[200 * MS : 260 * MS] = 0.1
    assert detect_vad_barge_in_ms(pcm) == 200
    assert detect_vad_barge_in_ms(pcm, consecutive_frames=3) == 200
    assert detect_vad_barge_in_ms(pcm, consecutive_frames=4) is None
    assert detect_vad_barge_in_ms(pcm, threshold_rms=0.2) is None
    assert detect_vad_barge_in_ms(pcm, frame_ms=10, consecutive_frames=6) == 200
    assert detect_vad_barge_in_ms(pcm, sample_rate=8000) == 400
    with pytest.raises(ValueError, match="consecutive_frames"):
        detect_vad_barge_in_ms(pcm, consecutive_frames=0)


# --- WAV export ---


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (2, 2, SR)
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2)


def test_export_truncates_agent_at_barge_in(tmp_path: Path, speech: np.ndarray) -> None:
    agent = tone(200, ms=1500)
    before = agent.copy()
    cut = 10_000
    heard, caller = export_stereo_call_wav(tmp_path / "call.wav", agent, speech, cut)

    assert np.array_equal(agent, before)
    assert heard.dtype == caller.dtype == np.float32
    assert heard.shape == caller.shape == speech.shape
    assert np.array_equal(heard[: cut - 64], agent[: cut - 64])
    assert not heard[cut:].any()
    gain = heard[cut - 64 : cut] / np.where(agent[cut - 64 : cut] == 0, 1, agent[cut - 64 : cut])
    nonzero = agent[cut - 64 : cut] != 0
    np.testing.assert_allclose(gain[nonzero], (np.arange(63, -1, -1) / 64)[nonzero], atol=1e-5)
    assert np.array_equal(caller, speech)

    pcm16 = read_wav(tmp_path / "call.wav")
    np.testing.assert_allclose(pcm16[:, 0] / 32767, heard, atol=1 / 32767)
    np.testing.assert_allclose(pcm16[:, 1] / 32767, caller, atol=1 / 32767)
    assert (tmp_path / "call.wav").read_bytes()[:4] == b"RIFF"


@pytest.mark.parametrize("cut", [None, 8000, 9000])
def test_export_without_interruption_keeps_agent_whole(tmp_path: Path, cut: int | None) -> None:
    agent = tone(200, ms=500)
    heard, caller = export_stereo_call_wav(str(tmp_path / "a.wav"), agent, np.zeros(9500), cut)
    assert np.array_equal(heard[:8000], agent)
    assert not heard[8000:].any()
    assert caller.shape == (9500,)


@pytest.mark.parametrize("cut", [-5, 0, 1, 30])
def test_export_cut_shorter_than_the_fade(tmp_path: Path, cut: int) -> None:
    heard, caller = export_stereo_call_wav(tmp_path / "a.wav", np.full(500, 0.5), np.zeros(10), cut)
    assert not heard[max(cut, 0) :].any()
    assert np.count_nonzero(heard) == max(cut - 1, 0)
    assert heard.shape == caller.shape == (500,)


def test_export_clamps_instead_of_wrapping(tmp_path: Path) -> None:
    export_stereo_call_wav(tmp_path / "a.wav", np.full(10, 2.0), np.full(10, -2.0), None)
    assert read_wav(tmp_path / "a.wav").tolist() == [[32767, -32767]] * 10


# --- peaks ---


def test_peaks_track_magnitude_per_bin() -> None:
    pcm = np.zeros(1200, dtype=np.float32)
    pcm[5] = -0.123456
    pcm[1199] = 0.5
    pcm[600] = 7.0
    peaks = downsample_peaks(pcm)
    assert len(peaks) == 120
    assert (peaks[0], peaks[60], peaks[119]) == (0.1235, 1.0, 0.5)
    assert sum(peaks) == pytest.approx(1.6235)
    assert json.dumps(peaks[:2]) == "[0.1235, 0.0]"


@pytest.mark.parametrize("size", [0, 1, 7, 119, 121, 32001])
def test_peaks_always_fill_every_bin(size: int) -> None:
    peaks = downsample_peaks(np.full(size, 0.25), bins=120)
    assert peaks == [0.25 if size else 0.0] * 120
