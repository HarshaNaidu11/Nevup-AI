# NevUp — Brain & Memory (Track 2)

Overview
 - Backend: FastAPI app exposing endpoints for memory retrieval, audit, and streaming coaching messages.
 - Storage: SQLite for raw trades/sessions; a lightweight vector store for session summaries (file: `vector_store.json`).
 - Ingestion: `scripts/ingest.py` flattens `nevup_seed_dataset.json` into the DB and vector store.

Quick start

1) Create a Python environment and install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) Ingest the provided dataset (updates `nevup_memory.db` and `vector_store.json`):
```bash
python scripts/ingest.py "C:\\Users\\nhars\\Downloads\\nevup_seed_dataset.json"
```

3) Run the app:
```bash
uvicorn app.main:app --reload --port 8000
```

4) Open http://localhost:8000/ to view the simple streaming UI.

Docker quick start

1) Create a `.env` file in the project root with:
```bash
GEMINI_API_KEY=your_key_here
```

2) Launch the full stack:
```bash
docker-compose up --build
```

3) What happens:
 - The container checks for `/app/data/nevup_memory.db`.
 - If the database does not exist, it ingests `data/nevup_seed_dataset.json`.
 - It then starts the FastAPI app on port `8000`.
 - SQLite and vector-store files persist in the local `data/` folder.

API examples

- Get context for a trader (semantic session summaries):
```powershell
curl http://localhost:8000/memory/f412f236-4edc-47a2-8f54-8763a6ed2ce8/context
```

- Audit references (verifies trade IDs exist):
```powershell
curl -X POST http://localhost:8000/audit `
  -H "Content-Type: application/json" `
  -d '{"references":[{"id":"0489b69e-a399-4277-a289-66239041b7c0"},{"id":"missing-trade-id"}]}'
```

- Stream session coaching analysis (SSE):
```powershell
curl -N -X POST http://localhost:8000/session/events `
  -H "Content-Type: application/json" `
  -d '{"trader_id":"f412f236-4edc-47a2-8f54-8763a6ed2ce8","session_id":"57651b39-b4f9-496c-9afb-36535f841fb4"}'
```

- Stream trade-by-trade explanation for referenced evidence:
```powershell
curl -N -X POST http://localhost:8000/session/explain `
  -H "Content-Type: application/json" `
  -d '{"trader_id":"f412f236-4edc-47a2-8f54-8763a6ed2ce8","session_id":"57651b39-b4f9-496c-9afb-36535f841fb4"}'
```

Notes
 - The project includes a mock `GeminiClient` in `app/gemini_client.py`. Replace the `stream` method with actual calls to Google's Generative API for production streaming.
 - To switch to ChromaDB, implement a new vector_store module that conforms to the `add` and `query` signatures used by `SimpleVectorStore`.

## Infrastructure & Setup

This project is containerized for instant deployment.

Prerequisites: Docker and a `.env` file with `GEMINI_API_KEY`.

Launch:
```bash
docker-compose up --build
```

What happens: The container self-provisions by ingesting the `nevup_seed_dataset.json` file into a persistent SQLite and vector-store layer, then starts the AI engine on port `8000`. No manual database setup is required.
