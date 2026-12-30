# Multilingual NoSQL Query System (v2.0)

An LLM-powered, RAG-augmented **Multilingual Natural Language to Read-Only MongoDB Query System** built with FastAPI, Streamlit, MongoDB, ChromaDB, and local Ollama (`qwen2.5:3b`).

Users can ask natural-language questions in **English, Marathi (मराठी), Hindi (हिंदी), Hinglish, Marathi-English, or Hindi-English** without memorizing fixed templates.

## Architecture

```text
User Question (EN / MR / HI / Hinglish / Mixed)
    │
    ▼
Prompt-Injection & Write Guard (backend/query_validator.py)
    │
    ▼
Language Understanding & Semantic Hint (backend/language_understanding.py)
    │
    ▼
Semantic Schema Retrieval / RAG (backend/schema_retrieval.py)
  ├─ ChromaDB top-K relevant collections
  └─ Live MongoDB field types, nullable flags & distinct categorical values
    │
    ▼
LLM Query Planner (backend/query_planner.py — Ollama qwen2.5:3b)
  └─ Strict JSON QueryPlan + 1 bounded retry with validation feedback
    │
    ▼
Security & Schema Validator (backend/query_validator.py)
  └─ Collection/field/operator allowlists, verified $lookup, pipeline check
    │
    ▼
Read-Only MongoDB Execution (backend/query_executor.py)
  └─ Timeouts, limits, internal field exclusion, divide-by-zero safe metrics
    │
    ▼
Grounded Natural-Language Response (backend/response_generator.py)
  └─ Answer in the user's language derived strictly from actual DB results
```

If Ollama is unreachable, a compact offline fallback (`backend/analytics.py`) safely handles basic queries and asks for clarification instead of returning unfiltered results.

For responsive queries, the API skips a separate Ollama translation call and sends the original multilingual question to the planner. `OLLAMA_FAST_TIMEOUT_SECONDS` caps each planning request (default 20 seconds); answer generation is capped at 12 seconds. If Ollama exceeds these limits, the safe fallback path is used.

## Supported Capabilities

- **Find, filter, sort, project, paginate** (`offset`, `limit`); dashboard pages results and can load up to 10,000 rows for display/CSV export
- **Nested boolean logic** (`$and`, `$or`) and safe comparison/regex operators
- **Aggregations**: `count`, `sum`, `avg`, `min`, `max`, `distinct`
- **Grouped analytics**: `count`, `count_distinct`, `sum`, `avg`, `min`, `max`, and computed **`percentage_where`** (e.g., attendance percentage per student or subject)
- **Post-group filters (`having`)** (e.g., students with attendance below 75%)
- **Verified cross-collection `$lookup` joins** (`attendance.roll_no → students.student_id`, `fees.roll_no → students.student_id`, `exams.student_id → students.student_id`, `exams.course_name → courses.course_name`, `teachers.subject → attendance.subject`)
- **Honest schema awareness**: explains when a requested field or relationship does not exist (never fabricates records)
- **UI features**: login/logout, multilingual query dashboard with example prompts, CSV export, flattened `$lookup` tables, generated query/pipeline viewer, searchable query history with re-run, live statistics & component health, and Schema/RAG Explorer with ChromaDB sync

## Quick Start (Windows PowerShell)

```powershell
# 1. Activate or create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env with your MongoDB URL, ADMIN_PASSWORD, and SESSION_SECRET

# 4. Ensure MongoDB is running and Ollama has the configured model
ollama pull qwen2.5:3b

# 5. Synchronize live MongoDB schemas into ChromaDB (RAG)
.\venv\Scripts\python.exe -m backend.schema_store

# 6. Start FastAPI backend
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 7. Start Streamlit frontend (in a second terminal)
.\venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```

Open `http://localhost:8501`.

## Optional Seed Scripts

All scripts read `MONGO_URL` and `DATABASE_NAME` from `.env`:

```powershell
.\venv\Scripts\python.exe test_mongodb.py
.\venv\Scripts\python.exe seed_data.py
.\venv\Scripts\python.exe standardize_students.py
.\venv\Scripts\python.exe seed_exams.py
.\venv\Scripts\python.exe backend/sample_data.py
```

> Seed scripts only remove records bearing their own `seed_source` marker.

## Testing

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

See also: [ARCHITECTURE.md](ARCHITECTURE.md), [API_DOCUMENTATION.md](API_DOCUMENTATION.md), [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md), and [TESTING_GUIDE.md](TESTING_GUIDE.md).
