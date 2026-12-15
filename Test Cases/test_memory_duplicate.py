
from app import save_or_update_memory

result = save_or_update_memory(
    "career_objective",
    "Saya ingin membangun karier dan menjadi seorang AI Engineer.",
    "profile"
)

print("Test 2 - Duplicate Detection:", result)
