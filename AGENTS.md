# AGENTS.md — Financial Filing Analyst

## Project Goal
Production-grade async Python backend that ingests financial filing PDFs (10-K/10-Q/earnings), parses tables locally, runs hybrid search in PostgreSQL (`pgvector`), and produces strictly validated JSON reports with page-level citations and deterministic Python math.

## Tech Stack (Locked)
- Python 3.12 managed strictly via `uv` (never `pip` or `poetry`).
- API & Async: `FastAPI`, `asyncio`, `httpx`, `pydantic` v2.
- PDF Parsing: `docling` (local CPU, $0 cost).
- Embeddings: `fastembed` (local CPU, $0 cost).
- AI Layer: `langchain-core` + `langgraph` + `langchain-google-genai` (or `langchain-groq`) with Pydantic v2 `with_structured_output()` (bounded 1–2 LLM calls max; free Gemini or Groq API).
- Storage & Queue: `PostgreSQL` + `pgvector`, `Redis`.
- Quality: `ruff` (lint/format), `pytest` (unit + eval tests).

## Commands
- Install/sync deps: `uv sync`
- Add a package: `uv add <package>`
- Lint & format: `uv run ruff check . --fix && uv run ruff format .`
- Run tests: `uv run pytest -x --tb=short`
- Start infra: `docker compose up -d`
- Init/verify DB schema: `uv run python -m app.core.init_db`
- Preview PDF parse/chunks: `uv run python -m app.ingestion.preview <path-to-pdf>`
- Ingest PDF into Postgres: `uv run python -m app.ingestion.ingest_cli <pdf> --company "<Name>" --type "<10-Q>" --period "<Period>"`
- Hybrid search filings: `uv run python -m app.retrieval.search_cli "<query>" [--type table] [--top-k 5]`
- Analyze filing (LangGraph + Gemini): `uv run python -m app.agent.analyze_cli "<question>" [--top-k 5]`
- Run FastAPI server locally: `uv run uvicorn app.main:app --reload`

## Modular Skills (Read When Relevant)
Before editing code in a specific domain, read the matching skill file in `ai/skills/`:
- `ai/skills/backend-and-ai-patterns.md` — Async rules, Pydantic schemas, math/citation guardrails.

## Boundaries
### ALWAYS
- Use type hints on every function signature and return type.
- Run `uv run ruff check .` and `uv run pytest` after code edits.
- Keep LLM arithmetic forbidden: every ratio, sum, or YoY % MUST be calculated in deterministic Python functions.
- Require `page_number` and `exact_quote` on every extracted financial metric.
- Explain architecture trade-offs briefly when proposing non-trivial changes.

### ASK FIRST
- Adding any new external dependency or paid API.
- Changing database schemas or Pydantic output contracts in `app/schemas/`.
- Introducing autonomous multi-loop agent behavior (we use bounded workflows only).

### NEVER
- Hardcode API keys or commit `.env`.
- Run blocking CPU/disk work (like Docling parsing or `fastembed`) directly inside a FastAPI `async def` route without offloading (`asyncio.to_thread` or a background worker).
- Use `pip install` or modify `.venv/` manually.

