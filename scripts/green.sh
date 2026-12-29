#!/bin/sh
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)

if [ ! -d "$ROOT/backend/.venv" ] || [ ! -d "$ROOT/frontend/node_modules" ]; then
  sh "$ROOT/scripts/setup-worktree.sh"
fi

(cd "$ROOT/backend" && uv run --python 3.12 pytest -q)
pnpm --dir "$ROOT/frontend" run typecheck
pnpm --dir "$ROOT/frontend" run test
pnpm --dir "$ROOT/frontend" run build >/dev/null
