
from rag import retrieve_relevant_chunks


# Pertanyaan pengguna
query = "Apa kegunaan fitur Memory pada aplikasi?"

# Jalankan semantic search
results = retrieve_relevant_chunks(
    query,
    top_k=3,
    min_similarity=0.0
)

print("User Question:", query)
print("Retrieved Chunks:", len(results))

for index, result in enumerate(results, start=1):

    print("\n==========================")
    print("Result:", index)
    print("Source:", result["filename"])
    print("Page:", result["page"])
    print("Chunk ID:", result["chunk_id"])
    print(
        "Similarity:",
        round(result["similarity"], 4)
    )
    print("Content:")
    print(result["content"])
