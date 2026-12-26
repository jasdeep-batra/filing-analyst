import tempfile
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.api.dependencies import get_analysis_graph, get_db_pool, get_embedder
from app.api.schemas import (
    AnalyzeRequest,
    DocumentSummary,
    HealthResponse,
    IngestResponse,
)
from app.ingestion.embedder import EmbedderProtocol
from app.ingestion.pipeline import ingest_pdf
from app.ingestion.repository import DocumentRepository
from app.schemas.report import FilingAnalysisReport

router = APIRouter()

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB safety cap
UPLOAD_CHUNK_BYTES = 64 * 1024  # 64 KiB streaming read size

DbPoolDep = Annotated[Any, Depends(get_db_pool)]
EmbedderDep = Annotated[EmbedderProtocol, Depends(get_embedder)]
GraphDep = Annotated[Any, Depends(get_analysis_graph)]


def _map_upstream_llm_error(exc: Exception) -> HTTPException:
    """Translate transient upstream LLM errors into accurate HTTP status codes."""
    msg = str(exc)
    if "503" in msg or "UNAVAILABLE" in msg:
        return HTTPException(
            status_code=503,
            detail="Upstream LLM provider is temporarily overloaded; retry shortly.",
        )
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return HTTPException(
            status_code=429,
            detail="Upstream LLM rate limit reached; retry shortly.",
        )
    return HTTPException(
        status_code=502,
        detail=f"Upstream LLM analysis failed: {type(exc).__name__}",
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check(pool: DbPoolDep) -> HealthResponse | JSONResponse:
    """Verify the service and PostgreSQL pool are reachable."""
    try:
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1;")
    except Exception:
        payload = HealthResponse(status="degraded", database="unreachable")
        return JSONResponse(status_code=503, content=payload.model_dump())
    return HealthResponse(status="ok", database="ok")


@router.get("/documents", response_model=list[DocumentSummary], tags=["documents"])
async def list_documents(pool: DbPoolDep) -> list[DocumentSummary]:
    """List ingested filings ordered by most recently updated."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, company_name, filing_type, period_label,
                   source_filename, status, page_count, updated_at
            FROM documents
            ORDER BY updated_at DESC
            LIMIT 50;
            """
        )
    return [DocumentSummary.model_validate(dict(row)) for row in rows]


@router.post("/documents/ingest", response_model=IngestResponse, tags=["documents"])
async def ingest_document(
    pool: DbPoolDep,
    embedder: EmbedderDep,
    file: Annotated[UploadFile, File(...)],
    company_name: Annotated[str, Form(..., min_length=1)],
    filing_type: Annotated[str, Form(..., min_length=1)],
    period_label: Annotated[str | None, Form()] = None,
    enable_ocr: Annotated[bool, Form()] = False,
) -> IngestResponse:
    """Upload a PDF filing, parse/embed idempotently, and store in Postgres."""
    safe_name = Path(file.filename or "").name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only .pdf files are supported.",
        )

    repo = DocumentRepository(pool)
    with tempfile.TemporaryDirectory(prefix="filing_upload_") as tmp_dir:
        dest_path = Path(tmp_dir) / safe_name
        total_bytes = 0
        with dest_path.open("wb") as out_file:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF exceeds the 50 MiB upload limit.",
                    )
                out_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

        try:
            result = await ingest_pdf(
                dest_path,
                company_name=company_name,
                filing_type=filing_type,
                period_label=period_label,
                enable_ocr=enable_ocr,
                repo=repo,
                embedder=embedder,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return IngestResponse(
        document_id=result.document_id,
        outcome=result.outcome,
        content_sha256=result.content_sha256,
        page_count=result.page_count,
        text_chunks=result.text_chunks,
        table_chunks=result.table_chunks,
    )


@router.post(
    "/documents/{document_id}/analyze",
    response_model=FilingAnalysisReport,
    tags=["analysis"],
)
async def analyze_document(
    document_id: UUID,
    payload: AnalyzeRequest,
    pool: DbPoolDep,
    graph: GraphDep,
) -> FilingAnalysisReport:
    """Run hybrid retrieval, Gemini extraction, and Decimal math for one filing."""
    async with pool.acquire() as conn:
        doc = await conn.fetchrow(
            """
            SELECT id, company_name, filing_type, status
            FROM documents
            WHERE id = $1;
            """,
            document_id,
        )

    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document {document_id} not found.",
        )
    if doc["status"] != "indexed":
        raise HTTPException(
            status_code=409,
            detail=(
                f"Document {document_id} is not ready for analysis "
                f"(status={doc['status']!r})."
            ),
        )

    try:
        final_state = await graph.ainvoke(
            {
                "document_id": doc["id"],
                "company_name": doc["company_name"],
                "filing_type": doc["filing_type"],
                "question": payload.question.strip(),
                "top_k": payload.top_k,
            }
        )
    except Exception as exc:
        raise _map_upstream_llm_error(exc) from exc

    report: FilingAnalysisReport = final_state["report"]
    return report