
from app import retrieve_relevant_memories

query = "Bagaimana saya melanjutkan belajar Python dan AI?"

results = retrieve_relevant_memories(query, top_k=3)

print("\nPertanyaan:", query)
print("\nRelevant Memories:")

for memory in results:
    print("--------------------------")
    print("Key:", memory["memory_key"])
    print("Value:", memory["memory_value"])
    print("Similarity:", round(memory["similarity"], 4))
