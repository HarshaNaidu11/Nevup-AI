#!/bin/sh
set -eu

DATA_DIR="${DATA_DIR:-/app/data}"
DB_FILE="${DB_FILE:-$DATA_DIR/nevup_memory.db}"
SEED_DATASET_PATH="${SEED_DATASET_PATH:-$DATA_DIR/nevup_seed_dataset.json}"

mkdir -p "$DATA_DIR"

if [ ! -f "$DB_FILE" ]; then
  echo "Database not found. Running seed ingestion..."
  python scripts/ingest.py "$SEED_DATASET_PATH"
else
  echo "Database already exists. Skipping ingestion."
fi

exec uvicorn app.main:app --host 0.0.0.0 --port 8000
