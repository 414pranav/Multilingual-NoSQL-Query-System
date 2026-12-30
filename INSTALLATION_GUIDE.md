# Installation Guide

## Prerequisites

- Python 3.11+
- MongoDB Community Server (or Atlas URI)
- Ollama with `qwen2.5:3b` (recommended for local free multilingual NLU & query planning)

## Step-by-Step Setup (Windows PowerShell)

```powershell
cd C:\Users\PRANAV\OneDrive\Desktop\Multilingual_NoSql_Project
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Generate a strong `SESSION_SECRET`:

```powershell
.\venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

Update `.env` with `MONGO_URL`, `DATABASE_NAME`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and `SESSION_SECRET`.
For production, use a MongoDB user with read-only permissions on the six data collections.

## Ollama Setup

```powershell
ollama pull qwen2.5:3b
ollama serve
```

Verify Ollama is reachable:

```powershell
ollama list
```

## ChromaDB Schema Sync

Synchronize live MongoDB field types, categorical values, and verified relationships into ChromaDB:

```powershell
.\venv\Scripts\python.exe -m backend.schema_store
```

You can also trigger re-sync anytime from the **Schema Explorer** page in the UI or via `POST /schema/sync`.

## Run the Application

Terminal 1 — FastAPI backend:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Streamlit frontend:

```powershell
.\venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```

Open `http://localhost:8501`.
