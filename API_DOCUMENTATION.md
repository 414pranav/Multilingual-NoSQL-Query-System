# API Documentation

Interactive Swagger UI is available at `http://127.0.0.1:8000/docs`.

## Authentication

### `POST /auth/login`
```json
{"username": "admin", "password": "your-password"}
```
Returns `{"access_token": "<token>", "token_type": "bearer"}`.

Include `Authorization: Bearer <token>` on all protected endpoints.

### `POST /auth/logout`
Revokes the active bearer session token.

## Public Endpoints

### `GET /`
Returns API name and version.

### `GET /health`
Verifies MongoDB connectivity (returns HTTP 503 if unavailable) and reports configured Ollama model and ChromaDB readiness.

## Protected Endpoints

### `GET /health/details`
Returns detailed component status for MongoDB, Ollama (`reachable`, `model_available`), and ChromaDB (`indexed_schemas`).

### `POST /ask`
Request:
```json
{"question": "Find students whose attendance is below 75 percent"}
```
Response keys:
- `status`: `"success"` or `"clarification"`
- `needs_clarification`: boolean
- `question`, `interpreted_question`, `detected_language`
- `nlu_source`: `"heuristic" | "ollama" | "offline_fallback"`
- `plan_source`: `"ollama" | "rules_fallback"`
- `retrieved_collections`: collections returned by ChromaDB RAG
- `collection`, `query_type` (`"find"` or `"aggregation"`)
- `mongo_filter`, `pipeline`, `generated_query`, `validated_plan`
- `record_count`, `results`, `answer`, `answer_text`, `answer_generation_status`
- `pagination`: bounded page size, offset, page number, and whether more rows may exist
- `explanation` (optional factual note, e.g., when deriving enrollment from `exams`)
- `execution_time_ms`

Prompt injection, write commands, unsafe operators, and unverified lookups are rejected or blocked before execution.

### `POST /ask/page`
Fetches another page without asking Ollama to regenerate the query plan. Requires the validated plan returned by `/ask` and an authenticated session.
```json
{
  "plan": {"collection": "students", "operation": "find", "filter": {}, "limit": 100, "offset": 0},
  "offset": 100,
  "limit": 100
}
```
Only validated read-only `find`, grouped, and distinct plans are accepted. Each request is capped by `MAX_QUERY_LIMIT`; offsets are bounded. The Streamlit dashboard offers page navigation and a “Load all results” action capped at 10,000 rows.

### `GET /ask?question=...`
Backward-compatible GET alias for `POST /ask`.

### `GET /schema`
Returns live-enriched collection schemas (field types, nullable flags, categorical sample values) and verified relationships.

### `POST /schema/sync`
Clears schema caches and re-synchronizes live MongoDB schemas into ChromaDB.

### `GET /history?limit=100`
Returns recent query history records sorted newest-first (bounded to 1–500).

### `DELETE /history`
Clears query history records.

### `GET /stats`
Returns document counts for `students`, `teachers`, `courses`, `attendance`, `fees`, `exams`, and `query_history`.

### `GET /students?limit=100`
Returns up to `MAX_QUERY_LIMIT` student documents (excluding internal fields `_id` and `seed_source`).
