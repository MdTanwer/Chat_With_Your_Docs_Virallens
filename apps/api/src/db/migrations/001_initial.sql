-- Initial PostgreSQL 16 + pgvector >= 0.8 schema with FORCE RLS and composite FKs

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- 1. Users & Revocable Opaque Sessions
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE sessions (
    id TEXT PRIMARY KEY, -- SHA-256 hash of opaque cookie token
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_sessions_user_id ON sessions(user_id);
CREATE INDEX idx_sessions_expires_at ON sessions(expires_at);

-- 2. Daily Usage Counter (Unaffected by conversation deletion)
CREATE TABLE daily_usage (
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    usage_date DATE NOT NULL DEFAULT CURRENT_DATE,
    message_count INT NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, usage_date)
);

-- 3. Logical Documents (No unique filename constraint — explicit versioning)
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    active_version_id UUID,
    deleted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (id, user_id)
);

CREATE INDEX idx_documents_user_active ON documents(user_id) WHERE deleted_at IS NULL;

-- 4. Immutable Document Versions
CREATE TABLE document_versions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    version_number INT NOT NULL,
    original_filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    content_hash TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    page_count INT,
    status TEXT NOT NULL CHECK (status IN ('uploading', 'processing', 'ready', 'superseded', 'failed')),
    processing_progress SMALLINT NOT NULL DEFAULT 0 CHECK (processing_progress >= 0 AND processing_progress <= 100),
    processing_stage TEXT,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    error_message TEXT,
    summary TEXT,
    topics TEXT[] DEFAULT '{}',
    suggested_questions TEXT[] DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, version_number),
    UNIQUE (id, user_id),
    UNIQUE (id, document_id),
    FOREIGN KEY (document_id, user_id) REFERENCES documents(id, user_id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX idx_one_active_version
    ON document_versions (document_id)
    WHERE is_active = TRUE;

CREATE INDEX idx_doc_versions_user_active
    ON document_versions (user_id, is_active, status);

-- 5. Document Chunks
CREATE TABLE document_chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id UUID NOT NULL,
    version_id UUID NOT NULL,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content_hash TEXT NOT NULL,
    page_number INT,
    section_path TEXT,
    block_type TEXT NOT NULL DEFAULT 'text' CHECK (block_type IN ('text', 'table', 'list', 'heading')),
    raw_content TEXT NOT NULL,
    contextual_content TEXT NOT NULL,
    token_count INT NOT NULL,
    injection_flagged BOOLEAN NOT NULL DEFAULT FALSE,
    embedding VECTOR(768) NOT NULL,
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(section_path, '') || ' ' || raw_content)
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (version_id, chunk_index),
    FOREIGN KEY (document_id, user_id) REFERENCES documents(id, user_id) ON DELETE CASCADE,
    FOREIGN KEY (version_id, user_id) REFERENCES document_versions(id, user_id) ON DELETE CASCADE
);

CREATE INDEX idx_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_chunks_fts_gin
    ON document_chunks USING gin (search_vector);

CREATE INDEX idx_chunks_user_doc_version
    ON document_chunks (user_id, document_id, version_id);

-- 6. Conversations & Messages
CREATE TABLE conversations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'New Chat',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (id, user_id)
);

CREATE TABLE messages (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    conversation_id UUID NOT NULL,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    abstained BOOLEAN NOT NULL DEFAULT FALSE,
    source_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    cited_document_ids UUID[] NOT NULL DEFAULT '{}',
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    decision_trace JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (conversation_id, user_id) REFERENCES conversations(id, user_id) ON DELETE CASCADE
);

CREATE INDEX idx_messages_conversation ON messages(conversation_id, created_at);

-- 7. Tie documents.active_version_id to a real version of the SAME document
ALTER TABLE documents
    ADD CONSTRAINT fk_documents_active_version
    FOREIGN KEY (active_version_id, id)
    REFERENCES document_versions (id, document_id)
    DEFERRABLE INITIALLY DEFERRED;

-- 8. Row-Level Security (Enforced Even for Table Owner)
DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY['daily_usage', 'documents', 'document_versions', 'document_chunks', 'conversations', 'messages']
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY;', tbl);
        EXECUTE format(
            'CREATE POLICY tenant_isolation ON %I USING (user_id = NULLIF(current_setting(''app.current_user_id'', true), '''')::uuid) WITH CHECK (user_id = NULLIF(current_setting(''app.current_user_id'', true), '''')::uuid);',
            tbl
        );
    END LOOP;
END $$;

-- 9. Roles & Grants
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;

GRANT SELECT (id, email, password_hash, created_at), INSERT ON users TO app_user;
GRANT SELECT, INSERT, DELETE ON sessions TO app_user;
GRANT SELECT, INSERT, UPDATE ON daily_usage TO app_user;
GRANT SELECT, INSERT, UPDATE, DELETE
    ON documents, document_versions, document_chunks, conversations, messages TO app_user;

CREATE SCHEMA IF NOT EXISTS pgboss AUTHORIZATION pgboss_user;
REVOKE ALL ON SCHEMA public FROM pgboss_user;
