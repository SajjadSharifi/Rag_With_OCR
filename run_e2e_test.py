import logging
from app.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main() -> None:
    rag = RAGPipeline()

    print("\n=== STEP 1: Initial Directory Ingestion ===")
    results = rag.ingest_directory()
    for r in results:
        print(f" - {r.doc_id} | status={r.status} | v{r.version} | chunks={r.chunks_count} | roles={r.allowed_roles}")

    print("\n=== STEP 2: Verify Incremental SHA-256 Skip ===")
    second_pass = rag.ingest_directory()
    skipped = sum(1 for r in second_pass if r.status == "skipped")
    print(f"Skipped unchanged files: {skipped}/{len(second_pass)}")

    print("\n=== STEP 3: RBAC & Hybrid Search E2E Test ===")
    # Replace this query with a real question from your downloaded Persian files
    test_query = "شرایط مرخصی یا ضوابط مالی چیست؟"

    role_scenarios = [
        ("Anonymous (Deny-by-Default)", []),
        ("Regular Employee", ["employee"]),
        ("Finance Staff", ["finance"]),
        ("Manager (Full Access)", ["manager"]),
    ]

    for label, roles in role_scenarios:
        response = rag.search(query=test_query, user_roles=roles)
        print(f"\n--- Scenario: {label} (roles={roles}) ---")
        print(f"Evidence found: {response.has_sufficient_evidence} | Latency: {response.latency_ms}")
        for hit in response.hits:
            preview = hit.text.replace("\n", " ")[:120]
            print(
                f"  {hit.source_label} [{hit.rerank_score:.3f}] "
                f"{hit.doc_id} (p.{hit.page_number} | {hit.section_title}): {preview}..."
            )


if __name__ == "__main__":
    main()