
import re

from rag import generate_rag_answer


# Evaluation dataset
TEST_CASES = [
    {
        "name": "Supported Question",
        "query": "Apa kegunaan fitur Memory pada aplikasi?",
        "expected_found": True,
        "expected_terms": [
            "memory",
            "menyimpan",
            "informasi penting"
        ]
    },
    {
        "name": "Unsupported Question",
        "query": "Apa warna logo perusahaan?",
        "expected_found": False,
        "expected_terms": [
            "tidak ditemukan"
        ]
    }
]


def evaluate_test_case(test_case):

    print("\n" + "=" * 60)
    print("TEST:", test_case["name"])
    print("=" * 60)

    result = generate_rag_answer(
        query=test_case["query"],
        top_k=3,
        min_similarity=0.3
    )

    answer = result["answer"]
    sources = result["sources"]

    print("Question:", test_case["query"])
    print("\nAnswer:")
    print(answer)

    # Check 1: Retrieval result
    retrieval_passed = (
        result["found"] == test_case["expected_found"]
    )

    # Check 2: Expected answer terms
    answer_lower = answer.lower()

    terms_passed = all(
        term.lower() in answer_lower
        for term in test_case["expected_terms"]
    )

    # Check 3: Citation validity
    citation_ids = set(
        re.findall(r"\[S\d+\]", answer)
    )

    available_source_ids = {
        f"[{source['source_id']}]"
        for source in sources
    }

    citation_passed = citation_ids.issubset(
        available_source_ids
    )

    # Check 4: Unsupported question must not have sources
    unsupported_passed = True

    if not test_case["expected_found"]:
        unsupported_passed = (
            len(sources) == 0
            and len(citation_ids) == 0
        )

    checks = {
        "Retrieval": retrieval_passed,
        "Expected Terms": terms_passed,
        "Citation Validity": citation_passed,
        "Unsupported Handling": unsupported_passed
    }

    print("\nEvaluation:")
    for check_name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{check_name}: {status}")

    test_passed = all(checks.values())

    print("\nTest Result:", "PASS" if test_passed else "FAIL")

    return checks


def run_evaluation():

    all_results = []

    for test_case in TEST_CASES:
        result = evaluate_test_case(test_case)
        all_results.append(result)

    total_checks = sum(
        len(result)
        for result in all_results
    )

    passed_checks = sum(
        sum(result.values())
        for result in all_results
    )

    failed_checks = total_checks - passed_checks

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    print("Total checks:", total_checks)
    print("Passed:", passed_checks)
    print("Failed:", failed_checks)

    if total_checks:
        pass_rate = (
            passed_checks / total_checks
        ) * 100

        print(f"Pass Rate: {pass_rate:.1f}%")

    if failed_checks == 0:
        print("\nOVERALL RESULT: PASS")
    else:
        print("\nOVERALL RESULT: NEEDS IMPROVEMENT")


if __name__ == "__main__":
    run_evaluation()
