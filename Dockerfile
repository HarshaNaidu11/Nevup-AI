FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    DB_FILE=/app/data/nevup_memory.db \
    VECTOR_STORE_PATH=/app/data/vector_store.json \
    SEED_DATASET_PATH=/app/data/nevup_seed_dataset.json \
    NEVUP_DB_URL=sqlite:////app/data/nevup_memory.db

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

RUN chmod +x /app/entrypoint.sh && \
    mkdir -p /app/data

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
