
from rag import (
    load_document,
    chunk_text,
    initialize_rag_tables,
    generate_embeddings,
    save_document_chunks,
    get_document_embeddings
)


# 1. Initialize database
initialize_rag_tables()

print("RAG database initialized.")


# 2. Load document
documents = load_document("sample.txt")


# 3. Generate chunks
chunks = chunk_text(
    documents,
    chunk_size=500,
    chunk_overlap=100
)

print("Total chunks:", len(chunks))


# 4. Test embedding generation
texts = [
    chunk["text"]
    for chunk in chunks
]

embeddings = generate_embeddings(texts)

print("Total embeddings:", len(embeddings))

if embeddings:
    print("Embedding dimensions:", len(embeddings[0]))


# 5. Save document and embeddings
document_id = save_document_chunks(chunks)

print("Document ID:", document_id)


# 6. Read stored embeddings
stored_data = get_document_embeddings()

print("Total stored embeddings:", len(stored_data))

if stored_data:
    print(
        "Stored vector dimensions:",
        len(stored_data[0]["embedding"])
    )

    print(
        "Source:",
        stored_data[0]["filename"]
    )

print("RAG embedding test completed.")
