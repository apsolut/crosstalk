#!/bin/sh
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)

echo "[1/5] Baseline green gate (pytest + tsc + vitest + vite build)..."
sh "$ROOT/scripts/green.sh"

TMP_OUT=$(mktemp -d)
trap 'rm -rf "$TMP_OUT"' EXIT

echo "[2/5] CLI sweep: Naive fails race window while Guarded (Heard) passes..."
(cd "$ROOT/backend" && uv run --python 3.12 python -m crosstalk sweep --scenario haper-refund-bargein --agent naive --json > "$TMP_OUT/naive_sweep.json")
(cd "$ROOT/backend" && uv run --python 3.12 python -m crosstalk sweep --scenario haper-refund-bargein --agent guarded --json > "$TMP_OUT/guarded_sweep.json")

(cd "$ROOT/backend" && uv run --python 3.12 python - "$TMP_OUT/naive_sweep.json" "$TMP_OUT/guarded_sweep.json" <<'PY'
import json, sys
naive = json.loads(open(sys.argv[1], encoding="utf-8").read())
guarded = json.loads(open(sys.argv[2], encoding="utf-8").read())
assert naive["total_cells"] >= 25, f"expected >=25 sweep cells, got {naive.get('total_cells')}"
assert naive["violation_cells"] > 0, "expected naive agent to have barge-in race violations"
assert guarded["violation_cells"] == 0, f"expected guarded agent to have 0 violations, got {guarded.get('violation_cells')}"
PY
)

echo "[3/5] CLI mutants + shrinker + playable WAV + security gate..."
(cd "$ROOT/backend" && uv run --python 3.12 python -m crosstalk mutants --json > "$TMP_OUT/mutants.json")
(cd "$ROOT/backend" && uv run --python 3.12 python -m crosstalk shrink --scenario haper-refund-bargein --seed 42 --out-dir "$TMP_OUT/shrunk" --json > "$TMP_OUT/shrink.json")

(cd "$ROOT/backend" && uv run --python 3.12 python - "$TMP_OUT/mutants.json" "$TMP_OUT/shrink.json" "$TMP_OUT/shrunk" <<'PY'
import json, os, sys, wave
muts = json.loads(open(sys.argv[1], encoding="utf-8").read())
assert muts["total"] >= 8, f"expected >=8 mutants, got {muts}"
assert muts["killed"] == muts["total"], f"expected 100% mutant kill rate, got {muts}"
assert len(muts["invariants_covered"]) >= 7, f"expected >=7 invariants covered, got {muts['invariants_covered']}"

shr = json.loads(open(sys.argv[2], encoding="utf-8").read())
assert shr["reproducible"] is True, "shrunk failure must replay identically"
trace_path = os.path.join(sys.argv[3], "trace.json")
wav_path = os.path.join(sys.argv[3], "call.wav")
assert os.path.isfile(trace_path), "missing trace.json from shrink"
assert os.path.isfile(wav_path), "missing call.wav from shrink"
trace = json.loads(open(trace_path, encoding="utf-8").read())
for key in ("said", "heard", "done", "events", "violations"):
    assert key in trace, f"trace missing {key}"
with wave.open(wav_path, "rb") as wf:
    assert wf.getnchannels() == 2, "expected stereo WAV (ch1=agent heard, ch2=caller+channel)"
    assert wf.getframerate() in (8000, 16000), f"unexpected sample rate {wf.getframerate()}"
    assert wf.getnframes() > 4000, "WAV too short"
PY
)

echo "[4/5] FastAPI + ElevenLabs ConvAI WebSocket adapter contract..."
(cd "$ROOT/backend" && uv run --python 3.12 python - <<'PY'
from fastapi.testclient import TestClient
from crosstalk.server import app

client = TestClient(app)
assert client.get("/api/health").status_code == 200
sc = client.get("/api/scenarios")
assert sc.status_code == 200 and len(sc.json()["scenarios"]) >= 4
sw = client.post("/api/sweep", json={"scenario_id": "haper-refund-bargein"})
assert sw.status_code == 200
body = sw.json()
assert body["naive"]["violation_cells"] > 0
assert body["guarded"]["violation_cells"] == 0
el = client.post("/api/elevenlabs/protocol-verify")
assert el.status_code == 200 and el.json()["verified"] is True
PY
)

echo "[5/5] Studio UI bundle & interactive acceptance markers..."
grep -rq "data-testid=\"race-map-grid\"" "$ROOT/frontend/src"
grep -rq "data-testid=\"timeline-said\"" "$ROOT/frontend/src"
grep -rq "data-testid=\"timeline-heard\"" "$ROOT/frontend/src"
grep -rq "data-testid=\"timeline-done\"" "$ROOT/frontend/src"
grep -rq "data-testid=\"forkline-nudge-slider\"" "$ROOT/frontend/src"
grep -rq "data-testid=\"ledger-diff-panel\"" "$ROOT/frontend/src"
grep -rq "data-testid=\"protocol-inspector-panel\"" "$ROOT/frontend/src"
test -f "$ROOT/frontend/dist/index.html"

echo "ACCEPTANCE PASSED: Crosstalk MVP predicate met."
