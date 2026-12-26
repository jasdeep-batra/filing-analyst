from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient

from app.api.dependencies import get_analysis_graph, get_db_pool, get_embedder
from app.main import create_app
from app.schemas.report import (
    Citation,
    ComputedMetric,
    ExtractedMetric,
    ExtractionStatus,
    FilingAnalysisReport,
    ScaleUnit,
)


class FakeConn:
    def __init__(
        self,
        *,
        rows: list[dict[str, Any]] | None = None,
        row: dict[str, Any] | None = None,
        fail_ping: bool = False,
    ) -> None:
        self._rows = rows or []
        self._row = row
        self._fail_ping = fail_ping

    async def fetchval(self, _sql: str, *_args: Any) -> int:
        if self._fail_ping:
            raise ConnectionError("Postgres unreachable")
        return 1

    async def fetch(self, _sql: str, *_args: Any) -> list[dict[str, Any]]:
        return self._rows

    async def fetchrow(self, _sql: str, *_args: Any) -> dict[str, Any] | None:
        return self._row


class FakeAcquire:
    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> FakeConn:
        return self._conn

    async def __aexit__(self, *_exc: object) -> None:
        return None


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self._conn)


class FakeGraph:
    def __init__(
        self,
        *,
        report: FilingAnalysisReport | None = None,
        error: Exception | None = None,
    ) -> None:
        self._report = report
        self._error = error

    async def ainvoke(self, _inputs: dict[str, Any]) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        return {"report": self._report}


class FakeEmbedder:
    expected_dim = 4

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 4 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 4


def _build_client(
    *,
    conn: FakeConn,
    graph: FakeGraph | None = None,
) -> TestClient:
    test_app = create_app(use_lifespan=False)
    test_app.dependency_overrides[get_db_pool] = lambda: FakePool(conn)
    test_app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    test_app.dependency_overrides[get_analysis_graph] = lambda: (
        graph or FakeGraph()
    )
    return TestClient(test_app)


def test_health_ok_when_postgres_responds() -> None:
    client = _build_client(conn=FakeConn())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "database": "ok"}


def test_health_returns_503_when_postgres_fails() -> None:
    client = _build_client(conn=FakeConn(fail_ping=True))
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json() == {"status": "degraded", "database": "unreachable"}


def test_list_documents_returns_metadata() -> None:
    doc_id = uuid4()
    row = {
        "id": doc_id,
        "company_name": "NVIDIA",
        "filing_type": "10-Q",
        "period_label": "FY27 Q3",
        "source_filename": "nvidia.pdf",
        "status": "indexed",
        "page_count": 62,
        "updated_at": datetime.now(UTC),
    }
    client = _build_client(conn=FakeConn(rows=[row]))
    resp = client.get("/documents")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["id"] == str(doc_id)
    assert data[0]["company_name"] == "NVIDIA"


def test_ingest_rejects_non_pdf_file() -> None:
    client = _build_client(conn=FakeConn())
    resp = client.post(
        "/documents/ingest",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"company_name": "NVIDIA", "filing_type": "10-Q"},
    )
    assert resp.status_code == 400
    assert ".pdf" in resp.json()["detail"]


def test_analyze_returns_404_for_unknown_document() -> None:
    client = _build_client(conn=FakeConn(row=None))
    resp = client.post(
        f"/documents/{uuid4()}/analyze",
        json={"question": "What was revenue?"},
    )
    assert resp.status_code == 404


def test_analyze_returns_409_when_document_not_indexed() -> None:
    doc_id = uuid4()
    row = {
        "id": doc_id,
        "company_name": "NVIDIA",
        "filing_type": "10-Q",
        "status": "processing",
    }
    client = _build_client(conn=FakeConn(row=row))
    resp = client.post(
        f"/documents/{doc_id}/analyze",
        json={"question": "What was revenue?"},
    )
    assert resp.status_code == 409


def test_analyze_returns_audited_report_on_success() -> None:
    doc_id = uuid4()
    row = {
        "id": doc_id,
        "company_name": "NVIDIA",
        "filing_type": "10-Q",
        "status": "indexed",
    }
    sample_report = FilingAnalysisReport(
        document_id=str(doc_id),
        company_name="NVIDIA",
        filing_type="10-Q",
        extracted_metrics=[
            ExtractedMetric(
                metric_name="revenue",
                period="FY27 Q3",
                status=ExtractionStatus.FOUND,
                raw_value=115844.0,
                scale=ScaleUnit.MILLIONS,
                currency="USD",
                citation=Citation(page_number=4, exact_quote="Revenue $ 115,844"),
            )
        ],
        computed_metrics=[
            ComputedMetric(
                metric_name="yoy_growth",
                status=ExtractionStatus.FOUND,
                value=Decimal("103.21"),
                unit=ScaleUnit.PERCENT,
                formula="((115844 - 57006) / abs(57006)) * 100 = 103.21%",
            )
        ],
        summary="Revenue was $115,844 million.",
        model_used="gemini-3.5-flash-lite",
    )
    client = _build_client(
        conn=FakeConn(row=row),
        graph=FakeGraph(report=sample_report),
    )
    resp = client.post(
        f"/documents/{doc_id}/analyze",
        json={"question": "What was revenue?", "top_k": 5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["company_name"] == "NVIDIA"
    assert body["computed_metrics"][0]["value"] == "103.21"


def test_analyze_maps_upstream_503_cleanly() -> None:
    doc_id = uuid4()
    row = {
        "id": doc_id,
        "company_name": "NVIDIA",
        "filing_type": "10-Q",
        "status": "indexed",
    }
    client = _build_client(
        conn=FakeConn(row=row),
        graph=FakeGraph(error=RuntimeError("503 UNAVAILABLE")),
    )
    resp = client.post(
        f"/documents/{doc_id}/analyze",
        json={"question": "What was revenue?"},
    )
    assert resp.status_code == 503