-- Optional schema only: no indexing/retrieval application is implemented.
CREATE EXTENSION IF NOT EXISTS vector;


CREATE TABLE IF NOT EXISTS research_documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename TEXT NOT NULL,
    uploaded_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id BIGINT NOT NULL
        REFERENCES research_documents(id)
        ON DELETE CASCADE,

    page_number INTEGER NOT NULL CHECK (page_number > 0),

    content TEXT NOT NULL,

    embedding VECTOR(384) NOT NULL
);
