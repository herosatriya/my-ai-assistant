
from rag import load_document, chunk_text


# Ganti dengan lokasi PDF atau TXT milik Anda
file_path = "sample.txt"


# 1. Load document
documents = load_document(file_path)

print("Jumlah halaman/dokumen:", len(documents))


# 2. Chunk document
chunks = chunk_text(
    documents,
    chunk_size=500,
    chunk_overlap=100
)

print("Jumlah chunks:", len(chunks))


# 3. Tampilkan hasil
for chunk in chunks[:3]:

    print("\n----------------------")

    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Chunk Index:", chunk["chunk_index"])
    print("Token Count:", chunk["token_count"])

    print("Content:")
    print(chunk["text"][:300])
