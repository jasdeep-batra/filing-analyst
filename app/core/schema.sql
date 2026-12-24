-- Enable pgvector extension (must run before any vector column or type registration)
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per unique uploaded financial filing PDF
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name TEXT NOT NULL,
    filing_type TEXT NOT NULL,
    period_label TEXT,
    source_filename TEXT NOT NULL,
    content_sha256 TEXT NOT NULL UNIQUE,
    page_count INTEGER CHECK (page_count IS NULL OR page_count >= 1),
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'indexed', 'failed')),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- One row per parsed prose block or Markdown financial table
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    chunk_type TEXT NOT NULL CHECK (chunk_type IN ('text', 'table')),
    section TEXT,
    content TEXT NOT NULL,
    token_count INTEGER CHECK (token_count IS NULL OR token_count >= 0),
    -- Matches EMBEDDING_DIM=384 (BAAI/bge-small-en-v1.5)
    embedding vector(384),
    -- Stored generated column stays synced automatically for keyword search
    search_vector tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(section, '') || ' ' || content)
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, chunk_index)
);

-- PostgreSQL does NOT auto-index foreign keys; speeds up filters and CASCADE deletes
CREATE INDEX IF NOT EXISTS idx_chunks_document_id
    ON document_chunks (document_id);

-- Approximate nearest-neighbor index for semantic retrieval (cosine distance <=>)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Inverted index for exact keyword retrieval (e.g., "EBITDA", "FY26", "Note 14")
CREATE INDEX IF NOT EXISTS idx_chunks_search_vector_gin
    ON document_chunks
    USING gin (search_vector);