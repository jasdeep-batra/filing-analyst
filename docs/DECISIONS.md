# Architecture Decision Log (ADR)

## ADR-001: `uv` over `pip`/`poetry`
- **Decision:** Use `uv` with Python 3.12.
- **Why:** Deterministic lockfile (`uv.lock`), 10–100x faster installs, single tool for Python version + venv + packages.
- **Trade-off:** Newer tool than `pip`, though now standard across modern US Python teams.

## ADR-002: `AGENTS.md` + `ai/skills/` over tool-specific rule files
- **Decision:** Keep all AI coding rules in `AGENTS.md` with modular skills in `ai/skills/`.
- **Why:** Open cross-tool standard; prevents rule drift between chat sessions and VS Code agents.
- **Trade-off:** Some older VS Code extensions need a 1-line pointer file to `AGENTS.md`.

## ADR-003: Modern LangChain + LangGraph over Pydantic AI
- **Decision:** Use `langchain-core` + `langgraph` with Pydantic v2 `with_structured_output()` instead of `pydantic-ai`.
- **Why:** Explicit state-graph control over the retrieval → extraction → deterministic-math pipeline, wide enterprise/large-cap adoption, and built-in path to checkpointing/human-in-the-loop without switching stacks.
- **Trade-off:** Slightly more state-dictionary boilerplate and manual LLM mocking in unit tests compared to Pydantic AI's native `TestModel`.

## ADR-004: Single Postgres (`pgvector`) + Redis (`noeviction`) in Docker Compose
- **Decision:** Run `pgvector/pgvector:pg16` and `redis:7-alpine` (`--maxmemory-policy noeviction`) bound to `127.0.0.1` with healthchecks.
- **Why:** One database handles relational metadata, full-text search, and vectors without sync bugs; `noeviction` prevents Redis from silently dropping queued job state; `127.0.0.1` avoids exposing local services on LAN.
- **Trade-off:** Dedicated vector DBs scale independently at massive vector counts; Postgres requires more tuning past tens of millions of vectors.

## ADR-005: Split `ExtractedMetric` / `ComputedMetric` with Cross-Field Grounding Invariants
- **Decision:** Use Pydantic v2 `extra="forbid"`, `frozen=True`, `allow_inf_nan=False`, and `@model_validator` requiring citations for `found` metrics; keep `float` at the LLM boundary and `Decimal` for Python math.
- **Why:** Prevents LLM arithmetic and un-cited hallucinations at the contract layer while avoiding JSON Schema incompatibilities some LLM APIs hit with `Decimal`.
- **Trade-off:** Stricter validation increases schema retry pressure if prompts are ambiguous.

## ADR-006: `asyncpg` + Raw Parameterized SQL (`schema.sql`) over ORM
- **Decision:** Use `asyncpg` connection pooling with plain SQL (`app/core/schema.sql`) instead of SQLAlchemy ORM or `psycopg` v3 async.
- **Why:** Works natively on Windows `ProactorEventLoop` and Linux without event-loop workarounds; full control over `pgvector` HNSW indexes, generated `tsvector` GIN columns, and idempotency constraints.
- **Trade-off:** More manual SQL and explicit migrations compared to SQLAlchemy + Alembic (migrations can be added once schema stabilizes).

## ADR-007: Hybrid-Search Schema (`HNSW` + Generated `tsvector` GIN) with `vector(384)`
- **Decision:** Store `embedding vector(384)` (matching `BAAI/bge-small-en-v1.5`) alongside a stored generated `tsvector` column and `content_sha256 UNIQUE` on `documents`.
- **Why:** Combines semantic similarity with exact financial term matching (`EBITDA`, `FY26`), prevents duplicate ingestion of identical PDFs, and works on an empty table (`HNSW` vs `IVFFlat`).
- **Trade-off:** Changing embedding model dimension requires altering the column and re-embedding chunks; `HNSW` uses more RAM than `IVFFlat`.

## ADR-008: Local Docling (`do_ocr=False` Default) + Table-Aware Chunking + Internal Dataclasses
- **Decision:** Parse PDFs locally with Docling (lazy-imported, `do_table_structure=True`, `do_ocr=False` default), represent internal pipeline structs with `@dataclass(frozen=True, slots=True)`, keep tables as isolated intact chunks, and never merge prose across pages or sections.
- **Why:** Zero API cost, column-aligned Markdown tables for financial numbers, fast `pytest`/startup via lazy imports, and honest 1-to-1 `page_number` citations.
- **Trade-off:** Higher RAM/CPU cost than `pypdf`; scanned image PDFs require `--ocr`; very large multi-page tables are not yet split by row with repeated headers.
## ADR-009: `fastembed` (`BAAI/bge-small-en-v1.5`) + Atomic SHA-256 Claim/Retry + `executemany`
- **Decision:** Generate 384-dim embeddings locally via `fastembed` (ONNX Runtime CPU) with `section + content` inputs; claim/deduplicate PDFs atomically on `content_sha256`; offload parsing/embedding via `asyncio.to_thread()`; bulk-save via `executemany()` inside one Postgres transaction.
- **Why:** Zero embedding cost, race-safe idempotency with clean retry of failed runs, non-blocking event loop, and no half-indexed documents on mid-run errors.
- **Trade-off:** `BAAI/bge-small-en-v1.5` truncates inputs past 512 tokens during embedding (full Markdown tables still remain intact in `content` and `search_vector`). `executemany()` trails `COPY` on 50k+ row bulk ETL loads, though it is fast and explicit for hundreds of chunks per filing.
## ADR-010: Single-Query Hybrid Retrieval (`HNSW` + `GIN`) Fused via RRF (`k=60`)
- **Decision:** Run vector similarity (`vector_candidates` CTE using pure `ORDER BY <=> LIMIT`) and keyword search (`websearch_to_tsquery` + `ts_rank_cd`) in one Postgres CTE query, fused via `FULL OUTER JOIN` Reciprocal Rank Fusion (`k=60`).
- **Why:** Combines semantic recall with exact filing jargon (`FY27`, `Note 14`), avoids adding incompatible score scales, preserves HNSW index scan planning, and returns only `top_k` chunk payloads over the wire.
- **Trade-off:** `websearch_to_tsquery` still ANDs unquoted words, so very long conversational queries rely mostly on the vector leg. No cross-encoder reranker yet (can layer over top RRF hits if evals warrant it).

## ADR-011: Pure Python `Decimal` Math Engine (`ROUND_HALF_UP`) With Formula Audit Trail
- **Decision:** Implement deterministic financial calculations (`pct_change`, `margin_pct`, `bps_change`, `ratio`) in `app/agent/math_tools.py` using Python's built-in `Decimal` (`ROUND_HALF_UP`), rejecting binary `float`, `bool`, and `NaN`/`Infinity`, and returning `MathResult` with an explicit substituted formula string.
- **Why:** Prevents LLM arithmetic hallucinations and IEEE-754 binary float rounding drift while providing an auditable calculation trace for every derived metric.
- **Trade-off:** Stricter input handling (`str`, `int`, or `Decimal` only) and using `abs(prior)` for negative-base percentage changes (whereas some analysts report `"N/M"` for loss-to-profit flips).

## ADR-012: Bounded 4-Station LangGraph DAG + Native JSON Schema + Scale-Safe Math Execution
- **Decision:** Wire a fixed 4-node LangGraph pipeline (`retrieve -> extract -> compute_math -> report`) using `ChatGoogleGenerativeAI.with_structured_output(..., method="json_schema")`, short-circuiting on 0 retrieved chunks, enforcing unit/scale equality before running `Decimal` math, and auditing cited page numbers against retrieved pages.
- **Why:** Guarantees at most 1 LLM call per request, prevents mental-math hallucinations and 1,000x unit-mismatch bugs, keeps unit tests fast/offline via Protocols, and surfaces citation drift explicitly in `warnings`.
- **Trade-off:** Single-pass retrieval cannot perform multi-hop follow-up searches yet (can later add one bounded conditional edge if evals show multi-hop misses).

## ADR-013: FastAPI App Factory + `lifespan` Resource Pool + Streaming Upload Guard
- **Decision:** Expose `GET /health`, `GET /documents`, `POST /documents/ingest`, and `POST /documents/{document_id}/analyze` via `create_app()` with a single `lifespan`-managed `asyncpg` pool, shared `FastEmbedder`, compiled LangGraph workflow, 64 KiB streaming PDF upload guard (50 MiB max), and explicit HTTP status mapping (`400`, `404`, `409`, `413`, `429`, `503`).
- **Why:** Reuses warm DB/model resources across requests, prevents memory exhaustion on large uploads, translates upstream LLM congestion cleanly to `503`/`429`, and enables 100% offline FastAPI `TestClient` tests via `dependency_overrides`.
- **Trade-off:** `/documents/ingest` currently executes inline rather than returning `202 Accepted` via a Redis background worker; fine for interactive single-filing demos and cleanly decoupleable later because `documents.status` already tracks the state machine.