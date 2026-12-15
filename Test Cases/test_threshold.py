
from app import retrieve_relevant_memories

queries = [
    "Bagaimana saya melanjutkan belajar AI Engineering?",
    "Apa tujuan karier saya?",
    "Bagaimana cara memasak nasi goreng?"
]

for query in queries:
    print("\nPertanyaan:", query)

    results = retrieve_relevant_memories(
        query,
        top_k=3,
        min_similarity=0.45
    )

    if results:
        for memory in results:
            print(
                memory["memory_key"],
                round(memory["similarity"], 4)
            )
    else:
        print("Tidak ada Memory yang relevan.")
