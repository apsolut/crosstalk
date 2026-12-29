#!/bin/sh
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)

(cd "$ROOT/backend" && uv sync --python 3.12 --frozen --link-mode=copy --quiet)
pnpm --dir "$ROOT/frontend" install --frozen-lockfile --prefer-offline --silent
