#!/bin/sh
set -eu

DATA_DIR="${V2_DATA_DIR:-/app/data/v2}"
PROFILE="${RUNTIME_PROFILE:-extractive_demo}"

# Initialize immutable V2 official bundle offline on first volume boot (zero network / zero feedback access)
if [ ! -f "${DATA_DIR}/ACTIVE_BUNDLE.json" ]; then
  if [ -f "/app/backend/data/raw/uit/data_uit.json" ] && [ -f "/app/backend/data/raw/cnpm/data_cnpm.json" ]; then
    echo "[entrypoint] Building & activating offline V2 bundle legacy_official_v1..."
    python -m uit_rag corpus migrate --data-dir "${DATA_DIR}" --bundle-id legacy_official_v1
    python -m uit_rag corpus activate --data-dir "${DATA_DIR}" --bundle legacy_official_v1
  else
    echo "[entrypoint] Raw corpus absent; building & activating synthetic campussim_s20261205 bundle..."
    python -m uit_rag corpus build --data-dir "${DATA_DIR}" --profile synthetic --seed 20261205 --bundle-id campussim_s20261205
    python -m uit_rag corpus activate --data-dir "${DATA_DIR}" --bundle campussim_s20261205
  fi
fi

exec python -m uit_rag serve --profile "${PROFILE}" --host 0.0.0.0 --port 8000
