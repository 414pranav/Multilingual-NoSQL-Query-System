# Project Analysis

## 1. Repository inventory

The repository is a compact Python project using FastAPI, PyMongo, Streamlit, Ollama, and an existing persistent ChromaDB directory.

| Path | Responsibility |
|---|---|
| `backend/main.py` | FastAPI application, MongoDB access, multilingual normalization, collection/filter detection, analytics, Ollama translation/query generation, history and statistics |
| `backend/schema.py` | Canonical collection and field descriptions |
| `backend/schema_store.py` | Standalone script that writes schemas to ChromaDB |
| `backend/schema_retrieval.py` | Standalone ChromaDB query example; it is not called by the API |
| `backend/sample_data.py` | Idempotent replacement of a small set of teachers, courses, attendance and fees records |
| `frontend/app.py` | Streamlit login, dashboard, result display and history UI |
| `seed_data.py` | Generates 1000 students and 10000 attendance records plus generated teachers, courses and fees |
| `seed_exams.py` | Generates exam records for existing students and courses |
| `standardize_students.py` | Converts generated student `roll_no` data to `student_id` and normalizes year values |
| `test_mongodb.py` | Manual MongoDB connectivity and print script |
| `backend/chroma_db/` | Existing persistent ChromaDB SQLite/data files |

There is no existing `requirements.txt`, `.env.example`, pytest suite, or formal backend package structure.

## 2. Architecture

```text
Streamlit frontend
        |
        | HTTP
        v
FastAPI backend
  |- MongoDB (college_db)
  |- rule-based multilingual parser
  |- Ollama translator/query helper
  |- ChromaDB schema scripts
  |- query_history collection
```

The API currently performs collection detection, language normalization, filter construction, analytics pipeline selection and execution. MongoDB is the source of truth for records. ChromaDB is not in the `/ask` execution path; its existing scripts only write/query a schema collection.

## 3. Data model

The target database is `college_db` with six collections:

- `students`
- `teachers`
- `courses`
- `attendance`
- `fees`
- `exams`

The preferred student reference is `student_id`. Existing seed records also use `roll_no` and the standardization script converts generated students. Attendance and fees should reference the student `roll_no`/`student_id` consistently. Courses use `course_id` and exams use `course_code`.

## 4. Baseline findings

### Positive findings

- All existing project Python files compile successfully.
- MongoDB is reachable on `mongodb://localhost:27017/`.
- Ollama is reachable and reports `qwen2.5:3b`.
- The project virtual environment contains FastAPI, PyMongo, Streamlit, ChromaDB and the required data libraries.
- The repository already contains substantial multilingual and analytics logic.
- The exam seed script is mostly marker-based and rerunnable.

### Critical issues

1. MongoDB credentials and all application settings are hardcoded in the backend and scripts.
2. Frontend login credentials are hardcoded and authentication is not enforced by the backend.
3. `/health` returns HTTP 200 even when MongoDB is disconnected.
4. `/ask` is unsafe for application robustness because it converts unexpected exceptions into raw 500 details.
5. The backend has no startup/shutdown MongoDB lifecycle management and creates a client at import time.
6. `save_query_history()` silently suppresses database errors.
7. Find queries can execute with a filter up to `limit=None`, potentially loading the complete collection.
8. `validate_filter()` does not recursively reject operator abuse, JavaScript values or unsupported comparison structures.
9. MongoDB query results may contain `ObjectId` values that cannot be encoded by FastAPI JSON serialization.
10. GET and POST ask endpoints duplicate request handling through a thin wrapper.
11. Query history and statistics expose data without authentication.

### Functional issues

1. `backend/schema.py` and the duplicate schema map in `backend/main.py` can diverge.
2. `schema_store.py` imports `backend.schema` but prints and mutates ChromaDB immediately on import.
3. `schema_retrieval.py` is a fixed hardcoded question and does not expose a reusable retrieval function.
4. ChromaDB is not used by `/ask`.
5. `standardize_students.py` exits by calling `exit()` and is destructive to only generated records, but it is not a reusable idempotent function.
6. `seed_data.py` deletes generated seed records before every rerun; it does not delete user-owned records but is not acceptable as a general migration.
7. Student seed output uses `roll_no`, then requires a separate standardization step.
8. Exam seed output may depend on all 1000 students and course dictionaries containing `course_code`, while `seed_data.py` courses use only `course_id` and `course_name`.
9. `backend/sample_data.py` uses roll numbers 101-103 that may not match standardized seed students.
10. Frontend CSV export is not implemented in the reviewed code.
11. Frontend login is local-only and compares plaintext constants.

### Security issues

- No password hashing or secure session token.
- No backend authorization.
- No CORS configuration.
- No request limits, except large text input is unconstrained.
- MongoDB credentials are not in environment variables.
- Ollama URL and model are hardcoded.
- Error details can expose database internals.
- Frontend contains credentials.
- Query logs print the question and filter to stdout.

### Performance issues

- 3967-line monolithic backend.
- Unbounded find operations.
- No MongoDB execution timeout helper.
- Analytics pipelines are not consistently optimized or limited.
- No startup index initialization.
- Repeated collection and schema definitions.
- ChromaDB and schema scripts can perform work at module import time.

### Testing and dependency issues

- No automated pytest suite.
- No manifest for reproducible installs.
- `test_mongodb.py` requires a live database and prints documents instead of asserting behavior.
- No mock database strategy.
- No test database configuration.
- No frontend/backend integration tests.

## 5. Prioritized implementation plan

1. Create shared environment/configuration, database lifecycle and schema modules.
2. Add bcrypt login and bearer-token authentication to FastAPI.
3. Secure `/ask`, history and statistics; add recursive query validation and limits.
4. Integrate ChromaDB as an optional schema retriever with a static-schema fallback.
5. Harden the seed scripts and add database initialization/index code.
6. Rewrite the Streamlit UI to use backend authentication and preserve useful result rendering.
7. Add pytest unit/API tests with fake databases and Ollama/Chroma mocks.
8. Add complete environment, installation, architecture and API documentation.
