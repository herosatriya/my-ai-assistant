from openai import OpenAI

# Menghubungkan Python ke Ollama lokal
client = OpenAI(
    base_url="http://localhost:11434/v1/",
    api_key="ollama"
)

print("Menghubungkan ke Qwen3 4B...")

response = client.chat.completions.create(
    model="qwen3:4b",
    messages=[
        {
            "role": "system",
            "content": "Anda adalah asisten AI pribadi."
        },
        {
            "role": "user",
            "content": "Jelaskan apa itu Python dalam 3 kalimat."
        }
    ]
)

print("\nJawaban Qwen3:")
print(response.choices[0].message.content)