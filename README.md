# RetrieveIQ

An evidence-first research assistant that answers questions from uploaded research papers with exact page-level citations.

> **Current Status:** Phase 0 — Project foundation, environment setup, Dockerized PostgreSQL & Qdrant, and FastAPI `/health` endpoint.

## Prerequisites

- Python 3.12+ (verified on Python 3.14)
- Docker & Docker Compose
- Git

## Quick Start

### 1. Configure Environment Variables

Copy `.env.example` to `.env` if it does not already exist:

```powershell
Copy-Item .env.example .env
```

### 2. Set Up Python Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 3. Start PostgreSQL and Qdrant

```powershell
docker compose config
docker compose up -d
docker compose ps
```

### 4. Run the FastAPI Backend

```powershell
cd backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify the health endpoint:

```powershell
curl.exe http://localhost:8000/health
# {"status":"ok"}
```

## Project Documentation

See [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) for architecture details, technology stack, and project rules.
