
from app import save_or_update_memory

result = save_or_update_memory(
    "favorite_programming_language",
    "Saya menggunakan Python untuk membangun aplikasi AI.",
    "preference"
)

print("Test 3 - New Memory:", result)
