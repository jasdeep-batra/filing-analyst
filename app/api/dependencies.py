from typing import Any

from fastapi import Request

from app.ingestion.embedder import EmbedderProtocol


def get_db_pool(request: Request) -> Any:
    """Return the shared asyncpg pool created during app lifespan."""
    return request.app.state.db_pool


def get_embedder(request: Request) -> EmbedderProtocol:
    """Return the shared FastEmbedder created during app lifespan."""
    return request.app.state.embedder


def get_analysis_graph(request: Request) -> Any:
    """Return the compiled LangGraph workflow created during app lifespan."""
    return request.app.state.analysis_graph