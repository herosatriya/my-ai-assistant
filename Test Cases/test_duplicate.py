
from app import find_similar_memory

test_text = (
    "Saya ingin membangun karier "
    "dan menjadi seorang AI Engineer."
)

result = find_similar_memory(
    test_text,
    threshold=0.75
)

if result:
    print("Potential Duplicate Found!")
    print("Memory Key:", result["memory_key"])
    print("Memory Value:", result["memory_value"])
    print("Similarity:", round(result["similarity"], 4))
else:
    print("Tidak ditemukan duplicate.")
