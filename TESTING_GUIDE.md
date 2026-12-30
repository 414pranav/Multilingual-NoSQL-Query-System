# Testing Guide

## Automated Unit & API Tests

The pytest suite uses isolated fake MongoDB collections and mocked LLM responses so tests run deterministically without mutating live data:

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

Coverage includes:
- Authentication (login, invalid login, logout revocation, protected routes)
- Prompt-injection & unsafe write/operator rejection (`$where`, `$function`, `$out`, `$merge`, unverified `$lookup`, backtracking regex)
- QueryPlan validation, numeric type checks, categorical case canonicalization, retry-with-feedback
- RAG top-K semantic schema selection & live field/type/value discovery (excluding `seed_source`)
- Aggregations (`count`, `sum`, `avg`, `min`, `max`, `distinct`, `group`, `count_distinct`, `percentage_where`, `having`, verified `$lookup`, pagination)
- Empty results & localized grounded fallback answers
- Multilingual language detection (EN, MR, HI, Hinglish, MR-EN, HI-EN)
- Offline rule-based fallback safety checks

## Live MongoDB Verification

```powershell
.\venv\Scripts\python.exe test_mongodb.py
```

## Live ChromaDB Schema Sync Check

```powershell
.\venv\Scripts\python.exe -m backend.schema_store
```

## Live Ollama Check

```powershell
curl.exe http://localhost:11434/api/tags
```
