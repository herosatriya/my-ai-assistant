
from app import save_or_update_memory

result = save_or_update_memory(
    "learning_goal",
    "Fokus menjadi AI Engineer dengan kemampuan membangun LLM Application",
    "profile"
)

print("Test 1 - Update Memory:", result)
