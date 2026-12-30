# Architecture

## Module Breakdown

| Module | Responsibility |
|---|---|
| `backend/config.py` | Environment-based `Settings` dataclass and structured logging setup |
| `backend/database.py` | MongoDB client lifecycle, collection allowlist helper, and index initialization |
| `backend/auth.py` | Bcrypt password verification and signed expiring bearer tokens |
| `backend/schema.py` | Canonical schema definitions, internal field exclusions, categorical fields, verified relationships, and notes |
| `backend/schema_store.py` | Builds rich semantic documents and syncs canonical/live schemas into ChromaDB |
| `backend/schema_retrieval.py` | Cached ChromaDB top-K semantic retrieval + TTL-cached live MongoDB `$sample`/`distinct` discovery |
| `backend/language_understanding.py` | Language/script detection (`en`, `mr`, `hi`, `hinglish`, `mr-en`, `hi-en`), Devanagari digit normalization, and LLM semantic search hint extraction |
| `backend/query_validator.py` | Strict Pydantic `QueryPlan`/`LookupSpec`, recursive filter/having/lookup validation, categorical case canonicalization, prompt-injection checks, and pipeline stage allowlisting |
| `backend/query_planner.py` | Token-efficient LLM query planner using ONLY RAG-retrieved collections + verified relationships, with 1 retry on validation error |
| `backend/query_executor.py` | Read-only MongoDB execution, backend-owned aggregation pipeline builder (`$lookup`, `count_distinct`, `percentage_where`, `having`), safe serialization, and non-fatal query history persistence |
| `backend/response_generator.py` | Grounded natural-language answer generation in the user's language with localized deterministic fallback |
| `backend/analytics.py` | Compact offline rule-based fallback used only when Ollama is unavailable |
| `backend/main.py` | Thin FastAPI application wiring all modules together with `lifespan` management |
| `frontend/app.py` | Streamlit UI: login, multilingual dashboard, example prompts, CSV export, history search/re-run, stats & health dashboard, Schema/RAG Explorer |

## Verified Relationships

- `attendance.roll_no` → `students.student_id` (many-to-one)
- `fees.roll_no` → `students.student_id` (many-to-one)
- `exams.student_id` → `students.student_id` (many-to-one)
- `exams.course_name` → `courses.course_name` (many-to-one)
- `teachers.subject` → `attendance.subject` (many-to-many)

Unverified cross-collection joins are rejected by `validate_lookup()`.

## Security Boundaries

- Strictly read-only: no `$out`, `$merge`, `$where`, `$function`, `$accumulator`, or write commands allowed.
- Raw LLM pipelines or code are never executed; every MongoDB pipeline is constructed in Python from a validated `QueryPlan` and re-checked by `validate_pipeline()`.
- Internal fields (`_id`, `seed_source`) are excluded from exposed schemas, query filters, and API results.
- Complexity bounds: max filter depth 5, max 40 filter nodes, max 30 `$in`/`$nin` items, max 3 sort fields, bounded `limit`/`offset`, regex safety checks, and server-side `maxTimeMS`.
- Authentication: bcrypt password check + signed bearer tokens required on all data/schema/history/stats routes.
