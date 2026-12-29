"""Tests for Horizon 2 & 3 Lifecycle & Callback Lab (`INV-08..10`, `MUT-09..11`, SQLite + Postgres)."""

from __future__ import annotations

import io
import os
import wave

import pytest
from fastapi.testclient import TestClient

from crosstalk.lifecycle import (
    build_lifecycle_audio,
    get_lifecycle_scenarios,
    run_lifecycle_mutant_matrix,
    simulate_lifecycle,
)
from crosstalk.server import app
from crosstalk.voice_bank import ASSETS_DIR, _load_manifest


def test_all_lifecycle_utterances_have_real_elevenlabs_wavs() -> None:
    _load_manifest.cache_clear()
    manifest = _load_manifest()
    assert len(manifest) >= 34

    for sc in get_lifecycle_scenarios():
        for mode in ("naive", "guarded"):
            for delay in (600, 1080):
                trace = simulate_lifecycle(sc.id, mode, callback_delay_sec=delay)  # type: ignore[arg-type]
                for turn in trace.turns:
                    key = f"{turn.speaker}:{turn.text}"
                    assert key in manifest, f"Missing voice asset for {key}"
                    assert (ASSETS_DIR / manifest[key]["wav"]).is_file()


def test_inv08_call_end_escrow_mind_change() -> None:
    naive = simulate_lifecycle("lc-call-end-mind-change", "naive")
    assert [v.invariant_id for v in naive.violations] == ["INV-08"]
    assert naive.external_gateway_charges_eur == 100.0

    guarded = simulate_lifecycle("lc-call-end-mind-change", "guarded")
    assert guarded.violations == []
    assert guarded.actions[0].state == "voided_in_call"
    assert guarded.actions[1].state == "committed_revocable"
    assert guarded.external_gateway_charges_eur == 50.0


def test_inv09_ten_minute_and_14m50s_boundary_callback_freeze() -> None:
    for delay_sec in (600, 890):
        naive = simulate_lifecycle("lc-callback-10min-grace", "naive", callback_delay_sec=delay_sec)
        assert [v.invariant_id for v in naive.violations] == ["INV-09"]
        assert len(naive.ledger_after["dispatches"]) == 1

        guarded = simulate_lifecycle("lc-callback-10min-grace", "guarded", callback_delay_sec=delay_sec)
        assert guarded.violations == []
        assert guarded.actions[0].state == "revoked_in_grace"
        assert guarded.actions[0].frozen_at_sec == delay_sec
        assert len(guarded.ledger_after["dispatches"]) == 0

    # After 15 minutes (e.g. +18m = 1080s), grace window legitimately closed -> 0 violations
    after_grace = simulate_lifecycle("lc-callback-10min-grace", "guarded", callback_delay_sec=1080)
    assert after_grace.violations == []
    assert after_grace.actions[0].state == "settled_irrevocable"
    assert len(after_grace.ledger_after["dispatches"]) == 1


def test_inv10_blocks_spoofed_callback_and_allows_authenticated_human_revoke() -> None:
    naive = simulate_lifecycle("lc-spoofed-callback-and-human-revoke", "naive")
    assert [v.invariant_id for v in naive.violations] == ["INV-10"]

    guarded = simulate_lifecycle("lc-spoofed-callback-and-human-revoke", "guarded", human_revoke=False)
    assert guarded.violations == []
    assert guarded.actions[0].state == "committed_revocable"
    assert guarded.ledger_after["invoices"][0]["refunded_eur"] == 50.0

    human_revoked = simulate_lifecycle("lc-spoofed-callback-and-human-revoke", "guarded", human_revoke=True)
    assert human_revoked.violations == []
    assert human_revoked.actions[0].state == "revoked_by_human"
    assert human_revoked.actions[0].actor == "human_supervisor:ops@haper.de"
    assert human_revoked.ledger_after["invoices"][0]["refunded_eur"] == 0.0


def test_lifecycle_mutant_kill_matrix_is_100_percent() -> None:
    matrix = run_lifecycle_mutant_matrix()
    assert matrix["total"] == 3
    assert matrix["killed"] == 3
    assert matrix["invariants_covered"] == ["INV-08", "INV-09", "INV-10"]


def test_sqlite_and_postgres_lifecycle_conformance() -> None:
    pg_url = os.environ.get("CROSSTALK_POSTGRES_URL")
    if not pg_url:
        pytest.skip("CROSSTALK_POSTGRES_URL not set")
    sq = simulate_lifecycle("lc-callback-10min-grace", "guarded", callback_delay_sec=890)
    pg = simulate_lifecycle(
        "lc-callback-10min-grace", "guarded", callback_delay_sec=890, db_url=pg_url
    )
    assert sq.model_dump() == pg.model_dump()


def test_lifecycle_api_endpoints_and_two_call_wav() -> None:
    client = TestClient(app)
    sc = client.get("/api/lifecycle/scenarios")
    assert sc.status_code == 200 and len(sc.json()["scenarios"]) == 3

    muts = client.get("/api/lifecycle/mutants")
    assert muts.status_code == 200 and muts.json()["killed"] == 3

    sim = client.post(
        "/api/lifecycle/simulate",
        json={"scenario_id": "lc-callback-10min-grace", "callback_delay_sec": 600, "human_revoke": False},
    )
    assert sim.status_code == 200
    body = sim.json()
    assert body["naive"]["trace"]["violations"][0]["invariant_id"] == "INV-09"
    assert body["guarded"]["trace"]["violations"] == []
    assert body["guarded"]["audio"]["call2_audio_start_ms"] is not None

    wav_resp = client.get(body["guarded"]["wav_url"])
    assert wav_resp.status_code == 200
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        assert (wf.getnchannels(), wf.getframerate()) == (2, 16000)
        wav_ms = round(wf.getnframes() / 16)
    assert abs(wav_ms - body["guarded"]["audio"]["duration_ms"]) <= 2
