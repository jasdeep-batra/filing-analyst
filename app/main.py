from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.agent.graph import build_analysis_graph
from app.agent.llm import GeminiExtractor, build_chat_model
from app.api.routes import router
from app.core.config import get_settings
from app.core.db import create_db_pool
from app.ingestion.embedder import FastEmbedder
from app.retrieval.hybrid import HybridRetriever


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared DB pool, embedder, and LangGraph once per process."""
    settings = get_settings()
    pool = await create_db_pool(settings)
    try:
        embedder = FastEmbedder(
            model_name=settings.embedding_model,
            expected_dim=settings.embedding_dim,
        )
        retriever = HybridRetriever(pool, embedder)
        chat_model = build_chat_model(settings)
        extractor = GeminiExtractor(chat_model)
        analysis_graph = build_analysis_graph(
            retriever=retriever,
            extractor=extractor,
            model_used=settings.llm_model,
        )

        app.state.settings = settings
        app.state.db_pool = pool
        app.state.embedder = embedder
        app.state.analysis_graph = analysis_graph
        yield
    finally:
        await pool.close()


def create_app(*, use_lifespan: bool = True) -> FastAPI:
    """Application factory enabling clean offline unit tests without Docker."""
    application = FastAPI(
        title="Financial Filing Analyst API",
        version="0.1.0",
        lifespan=lifespan if use_lifespan else None,
    )
    application.include_router(router)
    return application


app = create_app()