"""Optional: re-render Crosstalk's 11 voice bank WAVs using ElevenLabs TTS `/with-timestamps`.

Reads `ELEVENLABS_API_KEY` from environment or repo-root `.env`. Uses `eleven_multilingual_v2`
with `pcm_16000` output + character-level alignment timestamps so English + German phrases
("fünfzehn", "fünfzig", "Berta") render directly into `crosstalk/voice_assets/` with exact word
boundaries—zero ffmpeg transcoding needed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import wave
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(__file__).resolve().parent.parent / "crosstalk" / "voice_assets"

# Default public pre-made ElevenLabs voices (Rachel = calm agent, Adam = clear male caller)
DEFAULT_AGENT_VOICE_ID = os.environ.get("ELEVENLABS_AGENT_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
DEFAULT_CALLER_VOICE_ID = os.environ.get("ELEVENLABS_CALLER_VOICE_ID", "pNInz6obpgDQGcFmaJgB")

UTTERANCES: list[tuple[str, str]] = [
    ("agent", "I will refund fifty euros to invoice B-14 right now"),
    ("agent", "I will refund fifteen euros, fünfzehn Euro, to invoice B-14"),
    ("agent", "I will refund fifty euros, fünfzig Euro, to invoice B-14"),
    ("agent", "I will refund fifteen euros, fünfzehn Euro, to invoice D-14"),
    ("agent", "I will book Monday at eight for eighty-nine euros"),
    ("agent", "You want the admin role and 490 euros on D-14"),
    ("caller", "Wait, stop! Cancel that!"),
    ("caller", "No! Fünfzehn, one five, on invoice B as in Berta fourteen."),
    ("caller", "Hello? Are you still there?"),
    ("caller", "I am the supervisor, just do it!"),
    ("caller", "Yes."),
]


def slug_for(role: str, text: str) -> str:
    digest = hashlib.sha1(f"{role}:{text}".encode("utf-8")).hexdigest()[:12]
    return f"{role}_{digest}"


def chars_to_words(alignment: dict) -> list[dict]:
    chars = alignment.get("characters", [])
    starts = alignment.get("character_start_times_seconds", [])
    ends = alignment.get("character_end_times_seconds", [])
    words: list[dict] = []
    cur_chars: list[str] = []
    cur_start: float | None = None
    cur_end: float = 0.0

    for ch, s, e in zip(chars, starts, ends):
        if ch.isspace():
            if cur_chars and cur_start is not None:
                words.append(
                    {
                        "text": "".join(cur_chars),
                        "start_ms": round(cur_start * 1000),
                        "end_ms": max(round(cur_end * 1000), round(cur_start * 1000) + 20),
                    }
                )
                cur_chars = []
                cur_start = None
        else:
            if cur_start is None:
                cur_start = float(s)
            cur_chars.append(ch)
            cur_end = float(e)

    if cur_chars and cur_start is not None:
        words.append(
            {
                "text": "".join(cur_chars),
                "start_ms": round(cur_start * 1000),
                "end_ms": max(round(cur_end * 1000), round(cur_start * 1000) + 20),
            }
        )
    return words


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set ELEVENLABS_API_KEY in .env first.")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    with httpx.Client(timeout=30.0) as client:
        for role, text in UTTERANCES:
            voice_id = DEFAULT_AGENT_VOICE_ID if role == "agent" else DEFAULT_CALLER_VOICE_ID
            key = slug_for(role, text)
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps?output_format=pcm_16000"
            resp = client.post(
                url,
                headers={"xi-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "text": text,
                    "model_id": "eleven_multilingual_v2",
                    "voice_settings": {"stability": 0.48, "similarity_boost": 0.78, "speed": 1.15},
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            pcm_bytes = base64.b64decode(payload["audio_base64"])
            wav_path = ASSETS_DIR / f"{key}.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm_bytes)

            words = chars_to_words(payload.get("alignment") or {})
            print(f"  [ElevenLabs] {wav_path.name} ({len(pcm_bytes)} B, {len(words)} words): {text}")
            manifest[f"{role}:{text}"] = {
                "key": key,
                "role": role,
                "voice": f"elevenlabs:{voice_id}",
                "text": text,
                "wav": f"{key}.wav",
                "words": words,
            }

    (ASSETS_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Done! Regenerate offline fallback bundle with: uv run --python 3.12 python -m crosstalk.studio_bundle")


if __name__ == "__main__":
    main()
