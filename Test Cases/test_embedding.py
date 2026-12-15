
from app import generate_embedding

vector = generate_embedding("Saya sedang belajar Python untuk menjadi AI Engineer")

print("Embedding berhasil dibuat!")
print("Jumlah dimensi:", len(vector))
print("5 angka pertama:", vector[:5])
