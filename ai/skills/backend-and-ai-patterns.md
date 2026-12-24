# Skill: Backend & AI Engineering Patterns

## 1. Async & Event Loop Discipline
- FastAPI runs on a single-threaded `asyncio` event loop.
- Network I/O (DB queries, Redis, LLM calls) MUST use async clients (`asyncpg` / `psycopg` async, `redis.asyncio`, `httpx.AsyncClient`).
- CPU-heavy work (Docling PDF parsing, local `fastembed` embedding generation) MUST NOT block the event loop—offload to a worker or `asyncio.to_thread()`.
- Bound concurrent external LLM calls using `asyncio.Semaphore` + explicit timeouts + exponential backoff retries.

## 2. Zero-Hallucination Financial Rules
- **No LLM Math:** The LLM extracts raw numbers (`revenue_current`, `revenue_prior`) and units (`millions`, `crores`). Python calculates growth rates, margins, and ratios.
- **Abstention Over Guessing:** Every extracted field allows `None` + an explicit `status` (`found` | `not_found` | `ambiguous`). If a number isn't in the retrieved chunks, the model must abstain.
- **Strict Citations:** Every extracted metric must carry `page_number: int` and `exact_quote: str`.

## 3. Code & Patch Discipline
- Keep routes thin (`app/api/`): validate input, call a service function, return a Pydantic response model.
- No business logic inside FastAPI route handlers.
- Unit tests (`tests/`) MUST mock LLM calls so CI runs in seconds at $0 cost.