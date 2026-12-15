
from app import save_or_update_memory

tests = [
    {
        "key": "career_objective",
        "value": "Saya ingin membangun karier dan menjadi seorang AI Engineer."
    },
    {
        "key": "career_development",
        "value": "Target jangka panjang saya adalah menjadi AI Architect."
    },
    {
        "key": "hobby_cooking",
        "value": "Saya senang mencoba resep masakan baru pada akhir pekan."
    }
]

for test in tests:
    print("\n--------------------------")

    result = save_or_update_memory(
        test["key"],
        test["value"],
        "profile"
    )

    print("Key:", test["key"])
    print("Result:", result)
