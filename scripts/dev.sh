#!/usr/bin/env bash
# Launch FastAPI (:8000) + Vite (:5173). Ctrl+C stops both.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "✗ .venv missing. Create it:  mise exec -- python -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi
[[ -f .env ]] || cp .env.example .env
if [[ ! -d frontend/node_modules ]]; then
  (cd frontend && npm install --no-fund --no-audit)
fi
if ! ls data/cache/bengaluru_static_graph_*.pt >/dev/null 2>&1; then
  echo "→ building cached OSM road graph (one-time)…"
  "$PY" scripts/build_graph.py
fi

pids=()
cleanup() {
  trap - INT TERM EXIT
  echo; echo "→ stopping…"
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

"$PY" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
pids+=($!)
(cd frontend && exec npm run dev -- --host 127.0.0.1) &
pids+=($!)

echo "→ API      http://127.0.0.1:8000/docs"
echo "→ Frontend http://127.0.0.1:5173   (Ctrl+C to stop)"
wait -n "${pids[@]}"
