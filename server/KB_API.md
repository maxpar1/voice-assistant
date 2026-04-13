# RAG Knowledge Base API

This server now supports a per-user RAG knowledge base using local embeddings.

## Runtime

- Embedding model default: `Qwen/Qwen3-Embedding-0.6B`
- Vector storage: SQLite tables in your existing auth DB
- Retrieval: automatic on every `user.turn` in WebSocket sessions

## Start

```bash
uv run --active python voice_assistant_ws_server.py \
  --host 127.0.0.1 \
  --port 8765 \
  --kb-enabled \
  --kb-embedding-model Qwen/Qwen3-Embedding-0.6B
```

## Web Console

The server now serves a browser UI for text chat and KB management:

- `GET /`
- `GET /app`

Features:

- login/register with JWT auth
- text-only chat over `/ws/assistant`
- per-user history load + clear
- KB text ingestion
- KB document upload/list/delete

No separate frontend server is required for the first deployment.

## Auth

All KB endpoints require:

```text
Authorization: Bearer <access_token>
```

## Endpoints

### Status

`GET /kb/status`

- Shows model/device/load status
- Shows dependency availability (`transformers`, `torch`, `pypdf`)
- Shows current user's doc/chunk counts

### Ingest raw text

`POST /kb/text`

```json
{
  "title": "Loan Guide",
  "text": "Long reference text...",
  "source": "manual-note"
}
```

### Ingest document upload

`POST /kb/documents` (multipart/form-data)

- `file`: `.txt`, `.md`, `.markdown`, `.pdf`
- `title` (optional)

### List docs

`GET /kb/documents?limit=200`

### Delete doc

`DELETE /kb/documents/{document_id}`

### Search (debug/manual)

`POST /kb/search`

```json
{
  "query": "what is the payoff policy",
  "top_k": 5,
  "min_score": 0.2
}
```

## PDF support

If `/kb/status` shows `pypdf: false`, install it in your active env:

```bash
uv pip install pypdf
```
