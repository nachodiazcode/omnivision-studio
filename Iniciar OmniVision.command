#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1

PORT="${OMNIVISION_PORT:-8000}"
URL="http://127.0.0.1:${PORT}"

if curl -fsS "${URL}/api/health" >/dev/null 2>&1; then
  echo "OmniVision Studio ya está corriendo en ${URL}"
  open "${URL}"
  exit 0
fi

echo "Iniciando OmniVision Studio en ${URL} (GPU Apple Silicon)..."
echo "Deja esta ventana abierta mientras usas la app (Ctrl+C para cerrar)."

# Open browser automatically once the server responds
(
  for _ in $(seq 1 30); do
    if curl -fsS "${URL}/api/health" >/dev/null 2>&1; then
      open "${URL}"
      break
    fi
    sleep 0.5
  done
) &

cd "${DIR}"
exec "${DIR}/.venv/bin/uvicorn" app:app --host 127.0.0.1 --port "${PORT}"
