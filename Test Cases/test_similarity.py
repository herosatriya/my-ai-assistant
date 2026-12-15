
from app import generate_embedding, cosine_similarity

text_a = "Saya sedang belajar Python"
text_b = "Saya ingin mempelajari bahasa Python"
text_c = "Resep membuat nasi goreng"

vector_a = generate_embedding(text_a)
vector_b = generate_embedding(text_b)
vector_c = generate_embedding(text_c)

similarity_ab = cosine_similarity(vector_a, vector_b)
similarity_ac = cosine_similarity(vector_a, vector_c)

print("Similarity A dan B:", similarity_ab)
print("Similarity A dan C:", similarity_ac)
