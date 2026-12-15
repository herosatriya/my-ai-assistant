
from app import save_or_update_memory, get_memory_embeddings

result = save_or_update_memory(
    "learning_goal",
    "Fokus menjadi AI Engineer dengan kemampuan membangun LLM Application",
    "profile"
)

print("Memory status:", result)

embeddings = get_memory_embeddings()

print("\nJumlah embedding:", len(embeddings))

for item in embeddings:
    print("--------------------")
    print("ID:", item["id"])
    print("Key:", item["memory_key"])
    print("Embedding dimensions:", len(item["embedding"]))
