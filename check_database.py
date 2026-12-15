import sqlite3

conn = sqlite3.connect("chat_history.db")

memory_count = conn.execute(
    "SELECT COUNT(*) FROM memories"
).fetchone()[0]

embedding_count = conn.execute(
    "SELECT COUNT(*) FROM memory_embeddings"
).fetchone()[0]

print("Total Memory:", memory_count)
print("Total Embedding:", embedding_count)
print("Memory tanpa Embedding:", memory_count - embedding_count)

conn.close()