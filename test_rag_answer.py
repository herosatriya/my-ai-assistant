
from rag import generate_rag_answer


def test_supported_question():

    print("\n=== TEST 1: PERTANYAAN DIDUKUNG DOKUMEN ===")

    result = generate_rag_answer(
        query="Apa kegunaan fitur Memory pada aplikasi?",
        top_k=3,
        min_similarity=0.0
    )

    print("\nJawaban:")
    print(result["answer"])

    print("\nSumber:")
    for source in result["sources"]:
        print(source)

    print("\nRetrieval menemukan chunks:", result["found"])


def test_unsupported_question():

    print("\n=== TEST 2: PERTANYAAN TIDAK DIDUKUNG DOKUMEN ===")

    result = generate_rag_answer(
        query="Apa warna logo perusahaan?",
        top_k=3,
        min_similarity=0.3
    )

    print("\nJawaban:")
    print(result["answer"])

    print("\nSumber:")
    for source in result["sources"]:
        print(source)

    print("\nRetrieval menemukan chunks:", result["found"])


if __name__ == "__main__":

    test_supported_question()
    test_unsupported_question()
