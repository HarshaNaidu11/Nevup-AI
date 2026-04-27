# Design decisions for NevUp Brain & Memory

Choices made for the hackathon demo:

- Gemini: placeholder/mock streamer with clear integration point. A real deployment should replace `app.gemini_client.GeminiClient.stream` with code that opens a streaming connection to Google's Generative API using the provided API key. This keeps the architecture decoupled from any particular LLM provider while allowing streaming tokens into the UI to meet the 3s latency expectation.

- Vector DB: used a lightweight `SimpleVectorStore` built on `sentence-transformers` as a deterministic, dependency-light fallback to ChromaDB. This makes the demo runnable offline and still supports semantic retrieval of session summaries. The code includes a clear place to switch to ChromaDB (or another vector DB) if desired.

- Relational DB: SQLite via SQLAlchemy stores raw trades, sessions, and traders. This allows precise auditing: every claim the AI makes about a trade ID can be verified by querying `trades`.

- Anti-hallucination: every coaching message is produced from a prompt that explicitly includes session IDs and trade IDs. The `POST /audit` endpoint verifies trade IDs by querying SQLite and returns a boolean verdict for each reference.

- Streaming & latency: the Gemini adapter yields tokens which the backend forwards to the frontend incrementally as SSE (server-sent events). This minimizes time-to-first-token and simulates low-latency streaming. For production, the frontend and Gemini streaming should use chunked HTTP or websockets and ensure backpressure handling.

Trade-offs:
- Using `sentence-transformers` avoids adding an external vector DB but isn't as feature-rich as ChromaDB (no built-in metadata indexing, no vector persistence optimizations). For a production system, swap the `SimpleVectorStore` for Chroma with minimal changes.
