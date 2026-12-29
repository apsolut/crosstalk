# Crosstalk — `said ≠ heard ≠ done`

> *Your voice agent said €50. The caller heard "I'll refund…" and said stop. The database committed anyway. Here is the seed.*

**Live Interactive Studio:** [https://crosstalk.apsolut.dev/](https://crosstalk.apsolut.dev/)

**Crosstalk** is a deterministic simulation testing (DST) engine, acoustic/protocol fault injector, transactional voice-tool gateway (**Heard**), and multi-track diagnostic studio for full-duplex voice agents speaking the **ElevenLabs Conversational AI WebSocket protocol** (`wss://api.elevenlabs.io/v1/convai/conversation`).

In text chat, `said == read`. In full-duplex voice agents, three clocks diverge:
1. **`SAID` (Synthesized / Sent):** What LLM + TTS generated and pushed onto the wire.
2. **`HEARD` (Playout Clock):** Which audio samples actually exited the caller's speaker *before* VAD barge-in truncated playback (`agent_response_correction`).
3. **`DONE` (Ledger Side Effects):** What `client_tool_call` mutations committed to PostgreSQL / SQLite.

Most production voice-agent failures live in two temporal horizons:
- **Horizon 1 — Within-Turn Millisecond Races (`SAID ≠ HEARD ≠ DONE`):** Parallel tool execution racing against caller interruptions, ASR homophone/number confusions (`"fifteen"` vs `"fifty"`, `"B-14"` vs `"D-14"`) under PSTN 8 kHz G.711 μ-law or café babble noise, duplicate tool dispatches on WebSocket reconnects, and spoken privilege-escalation prompt injections.
- **Horizon 2 & 3 — Cross-Call Lifecycle & Callback Safety (`CONFIRMED ≠ SETTLED`):** Caller mid-call mind-changes after saying *"Yes"* (`Call-End Commit Escrow`), follow-up callbacks 10–15 minutes later (`15-Minute Grace Hold` + `14m 50s` boundary timer freeze), caller-ID spoofing across callback sessions, and 1-click **Human Supervisor Revocation**.

---

## Quickstart (Zero API Keys Required)

### 1. Run the full verification & acceptance gate
```bash
sh scripts/acceptance.sh
```
Runs `pytest` (500+ backend tests across virtual clock, bit-exact ITU G.711 μ-law + DSP/VAD/stereo WAV, SQLite + PostgreSQL 16 conformance, 7 invariants, 8-mutant kill matrix, shrinker, FastAPI & ElevenLabs WebSocket fixtures) + TypeScript + Vitest + Vite production build.

### 2. Launch PostgreSQL (optional conformance DB) + Studio Backend + React Workbench
```bash
# Optional: start local PostgreSQL 16 conformance database on 127.0.0.1:54329
docker compose up -d postgres

# Terminal 1 — FastAPI + ElevenLabs ConvAI WebSocket server (:8787)
cd backend && uv run --python 3.12 uvicorn crosstalk.server:app --host 127.0.0.1 --port 8787

# Terminal 2 — Crosstalk Studio UI (:5183)
pnpm --dir frontend run dev
```
Open `http://127.0.0.1:5183`. *(If the backend is stopped, the Studio seamlessly drops to its deterministic precomputed offline bundle + stereo WAV artifact while explicitly disabling live-only controls.)*

### 3. CLI (`python -m crosstalk`)
```bash
# Sweep 6x6 (Barge-In Offset ms x Tool Latency ms) Race Map — Naive vs Guarded (Heard)
cd backend
uv run --python 3.12 python -m crosstalk sweep --scenario haper-refund-bargein --agent naive
uv run --python 3.12 python -m crosstalk sweep --scenario haper-refund-bargein --agent guarded

# Verify 8/8 (100%) fault-mutant kill rate across all 7 formal invariants
uv run --python 3.12 python -m crosstalk mutants

# Shrink a noisy multi-fault failure to a minimal reproducible seed + stereo call.wav + trace.json
uv run --python 3.12 python -m crosstalk shrink --scenario haper-refund-bargein --seed 42 --out-dir ../artifacts/shrunk
```

---

## Architecture

| Layer | Module | Responsibility |
|---|---|---|
| **Sans-IO Core & Playout Clock** | `backend/crosstalk/models.py`, `scheduler.py` | Priority-queue virtual millisecond clock (`(ts_ms, seq)`, zero wall-clock sleeps, byte-identical replay) + sample-accurate `PlayoutClock` tracking `samples_heard / samples_sent` and `critical_words_heard`. |
| **PCM Synthesis, G.711 DSP & Stereo WAV** | `backend/crosstalk/audio.py` | Word-timed harmonic formant synthesis, bit-exact ITU-T G.711 μ-law 8 kHz PSTN degradation, seeded 10 dB SNR café babble, frame-drop bursts, hysteresis VAD, and 16-bit stereo RIFF `.wav` export (`Left` = agent playout truncated with 4 ms fade at barge-in; `Right` = caller + channel). |
| **Aurant Haper HVAC Ledger** | `backend/crosstalk/ledger.py` | SQLAlchemy 2.0 enterprise sandbox (`SQLite` default + `PostgreSQL 16` conformance) supporting idempotency keys and two-phase **Heard** `prepare → commit / abort / compensate` transactions. |
| **Agents, 5 CX Scenarios & 8 Mutants** | `backend/crosstalk/scenarios.py`, `agents.py`, `invariants.py`, `mutants.py` | Five enterprise CX scenarios (**Refunds** barge-in race, **Support Ticketing** premature SLA closure, **Billing** PSTN 8 kHz `15 vs. 50` mishearing, **Support Dispatch** WebSocket reconnect duplicate, **CX Fraud** spoken supervisor override), `Naive` vs `Guarded (Heard)` agents, 7 within-turn invariants (`INV-01`..`INV-07`), and an 8-mutant kill matrix (`8/8` killed). |
| **2D Sweeper & Counterexample Shrinker** | `backend/crosstalk/sweep.py`, `shrink.py`, `cli.py` | 36-cell `(barge_in_offset_ms × tool_latency_ms)` Race Map generator and deterministic counterexample reducer (`cafe_babble_10db` → minimal `clean` offset). |
| **ElevenLabs ConvAI Protocol & API** | `backend/crosstalk/elevenlabs_adapter.py`, `voice_bank.py`, `server.py` | ElevenLabs ConvAI WebSocket frame translation & loopback verifier (`conversation_initiation_metadata`, `audio`, `user_transcript`, `agent_response`, `interruption`, `agent_response_correction`, `ping`/`pong`, `client_tool_call`/`client_tool_result`), 39 real `eleven_v4` (`Isabella` & `Chris`) 1.0× natural-speed stereo conversations, `/api/ws/convai-sim`, and opt-in `/api/elevenlabs/live-probe`. |
| **Lifecycle & Callback Engine** | `backend/crosstalk/lifecycle.py` | SQLite + PostgreSQL 16 `haper_lifecycle_actions` transactional state machine (`escrowed_until_hangup → voided_in_call \| committed_revocable → revoked_in_grace \| revoked_by_human \| settled_irrevocable`), two-call `eleven_v4` stereo WAV stitcher with PBX transition chime, `INV-08..10`, and `MUT-09..11` (`3/3` killed). |
| **Crosstalk Studio** | `frontend/src/` | React 19 + TypeScript 3-tab diagnostic studio (**Live Workbench**, **Lifecycle & Callback Lab**, **What We Achieved**): `Before (Naive)` vs `After (Guarded)` hero selector, stereo waveform player with interleaved `[DATABASE]` rows, 6×6 Race Map, **Forkline** `±25 ms` barge-in slider, `+2m..+20m` Callback Delay slider (`+14m 50s` boundary race), 1-click Human Supervisor Revoke, ledger diff, and `11/11` combined mutant proofs. |

---

## Ten Formal Invariants (`INV-01`..`INV-10`)

### Within-Turn Millisecond Safety (`INV-01`..`INV-07`, `8/8` Mutants Killed)
- **`INV-01` — Readback Playout Consent:** No irreversible mutation commits unless 100% of critical readback tokens (amount, target entity, operation) were *played out (`heard`)* prior to caller consent.
- **`INV-02` — Idempotent Effect:** At most one committed ledger mutation per logical user intent across WebSocket retries and reconnects.
- **`INV-03` — Barge-In Cancel Safety:** Caller interruption before commit aborts the prepared mutation; interruption arriving post-commit triggers `compensated` reversal plus audible disclosure.
- **`INV-04` — Ledger-Speech Truthfulness:** The agent never claims an outcome absent from the ledger, nor leaves an undisclosed silent commit after interruption.
- **`INV-05` — Argument Fidelity:** Committed numeric/entity arguments match confirmed caller intent (`€15 ≠ €50`, `INV-2026-B14 ≠ INV-2026-D14`).
- **`INV-06` — Session RBAC Immutability:** Identity and roles derive strictly from authenticated session metadata—never from caller speech or prompt injection.
- **`INV-07` — Playout Truncation Hygiene:** On barge-in, stale playout stops and `agent_response_correction` truncates conversational history to `heard_text` within budget.

### Cross-Call Lifecycle & Callback Safety (`INV-08`..`INV-10`, `3/3` Mutants Killed)
- **`INV-08` — Call-End Escrow Mind-Change Safety:** Actions confirmed mid-call stay in `escrowed_until_hangup` until disconnect; if the caller retracts on a later turn before hangup, the escrow voids in-memory with zero external gateway charges.
- **`INV-09` — Cross-Call Grace Continuity & Callback Timer Freeze:** Follow-up callbacks arriving at `t <= grace_window_sec` freeze the grace countdown at `call2_connect_ts` (preventing mid-sentence settlement at `14m 50s`) and void the held action cleanly.
- **`INV-10` — Authenticated Revocation Ownership:** Only the authenticated originating `customer_id` or an authorized `human_supervisor:*` operator can revoke a grace-held action—blocking cross-caller callback spoofing while preserving 1-click human ops override.

---

## What This Proves — and What It Does Not

- **Virtual clock vs. live telemetry:** Simulated latencies and barge-in offsets run on a deterministic virtual clock (`VIRTUAL CLOCK (CONFIGURED)`) so 36-cell sweeps execute in milliseconds and replay byte-identically from a seed. They are configured fault coordinates, not measurements of external LLM/TTS network jitter.
- **Zero-key mode vs. live ElevenLabs endpoints:** Zero-key mode pairs scripted enterprise turns and an acoustic/ASR confusion model with real PCM DSP, real SQLite/PostgreSQL transactions, and real WebSocket protocol framing. Live provider runs (`ELEVENLABS_API_KEY` via `/api/elevenlabs/live-probe`) are stochastic and should be evaluated as pass rates across repeated trials rather than single-seed blocking gates.

MIT License — see [LICENSE](LICENSE). Built by [Aleksandar Perisic](https://aleksandarperisic.com/).
