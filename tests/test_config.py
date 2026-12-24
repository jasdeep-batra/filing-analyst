from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "postgres_user": "analyst",
        "postgres_password": "simple_password",
        "postgres_db": "filing_analyst",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


def test_database_url_encodes_special_characters() -> None:
    settings = _make_settings(postgres_password="p@ss:w#rd/1")
    assert "p%40ss%3Aw%23rd%2F1" in settings.database_url
    assert "p@ss:w#rd/1" not in repr(settings)
    assert "database_url" not in settings.model_dump()


def test_pool_max_smaller_than_min_is_rejected() -> None:
    with pytest.raises(ValidationError, match="db_pool_max_size"):
        _make_settings(db_pool_min_size=5, db_pool_max_size=2)


def test_schema_vector_dim_matches_default_config() -> None:
    settings = _make_settings()
    schema_sql = Path("app/core/schema.sql").read_text(encoding="utf-8")
    assert f"vector({settings.embedding_dim})" in schema_sql