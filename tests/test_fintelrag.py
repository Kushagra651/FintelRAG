"""Offline unit & integration tests for FintelRAG retrieval, chunking, reranking, and citation grounding."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import EMBEDDING_DIM
from document_processor import DocumentProcessor
from qdrant_manager import QdrantManager
from query_decomposition import QueryDecomposer
from reranker import Reranker, compute_hybrid_lexical_score, extract_rerank_snippet
from retrieval import parse_citations, validate_and_ground_citations


def test_section_and_table_preserving_chunking():
    sample_10k = """UNITED STATES SECURITIES AND EXCHANGE COMMISSION
FORM 10-K
For the fiscal year ended December 31, 2025
PALANTIR TECHNOLOGIES INC.

Item 1A. Risk Factors
Our business is subject to significant customer concentration risks. A limited number of government and commercial customers account for a substantial portion of our annual revenue, and long procurement cycles can delay contract execution across global regions.

Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations
Commercial momentum accelerated in fiscal 2025 due to U.S. AIP deployments across enterprise accounts.

Revenue by segment (in thousands):
| Segment | Year Ended Dec 31, 2025 | Year Ended Dec 31, 2024 | YoY Change |
|---|---|---|---|
| Government Revenue | $2,402,287 | $1,569,605 | 53% |
| Commercial Revenue | $2,073,159 | $1,295,902 | 60% |
| Total Revenue | $4,475,446 | $2,865,507 | 56% |

Item 8. Financial Statements and Supplementary Data
Consolidated balance sheets and audited statements of operations are presented below with accompanying notes for fiscal years 2025 and 2024, prepared in accordance with U.S. GAAP accounting standards.
"""
    processor = DocumentProcessor(chunk_size=450, chunk_overlap=80, max_table_chunk_size=1200)
    chunks = processor.chunk_by_section(
        sample_10k,
        {"company": "Palantir", "source_file": "Palantir_10K.pdf"},
    )

    assert len(chunks) >= 3
    sections = {c["section"] for c in chunks}
    assert {"risk_factors", "mda", "financials"} <= sections

    for c in chunks:
        assert c["company"] == "palantir"
        assert c["fiscal_year"] == "FY2025"
        assert c["text"].startswith("Company: PALANTIR | Filing: FY2025 10-K | Section:")

    table_chunks = [c for c in chunks if "[Financial Table" in c["text"]]
    assert len(table_chunks) == 1
    table_body = table_chunks[0]["text"]
    assert "$2,402,287" in table_body
    assert "$2,073,159" in table_body
    assert "$4,475,446" in table_body


def test_large_table_splits_on_rows_and_propagates_headers():
    rows = [
        "| Metric | FY2025 | FY2024 |",
        "|---|---|---|",
    ] + [
        f"| Product Line {idx:02d} | ${1000 + idx * 25:,} | ${900 + idx * 20:,} |"
        for idx in range(1, 18)
    ]
    text = "Item 8. Financial Statements\n\n" + "\n".join(rows)
    processor = DocumentProcessor(chunk_size=300, chunk_overlap=50, max_table_chunk_size=360)
    chunks = processor.chunk_by_section(
        text,
        {"company": "apple", "source_file": "Apple_2025_10K.pdf"},
    )

    assert len(chunks) >= 2
    for c in chunks:
        assert "| Metric | FY2025 | FY2024 |" in c["text"]
        assert "[Financial Table" in c["text"]


def test_dynamic_company_discovery_and_routing(tmp_path: Path):
    # 1. Default 6 companies including Amazon + aliases resolve via zero-LLM regex
    decomposer = QueryDecomposer(use_groq=False)
    single_amzn = decomposer.decompose_query("What was AMZN's AWS revenue growth in FY2025?")
    assert not single_amzn["needs_decomposition"]
    assert single_amzn["sub_queries"][0]["company"] == "amazon"
    assert decomposer.route_to_company(single_amzn["sub_queries"][0]) == {"company": "amazon"}

    single_goog = decomposer.decompose_query("What operating income did Alphabet report in FY2025?")
    assert single_goog["sub_queries"][0]["company"] == "google"

    # 2. Multi-company comparative query falls back deterministically when LLM is unavailable
    with patch.object(QueryDecomposer, "_call_llm", side_effect=RuntimeError("offline")):
        comp = decomposer.decompose_query("Compare Amazon AWS and Microsoft Cloud revenue in FY2025.")
    assert comp["needs_decomposition"] is True
    assert comp["is_comparative"] is True
    assert [sq["company"] for sq in comp["sub_queries"]] == ["amazon", "microsoft"]

    # 3. Dynamic discovery of a brand-new company folder added to data_dir
    nvda_dir = tmp_path / "nvidia"
    nvda_dir.mkdir()
    (nvda_dir / "nvidia_fy2025_10k.pdf").write_bytes(b"%PDF-1.4 dummy")

    custom_decomposer = QueryDecomposer(use_groq=False, data_dir=str(tmp_path))
    assert "nvidia" in custom_decomposer.companies
    nvda_route = custom_decomposer.decompose_query("What were Nvidia data center revenues in FY2025?")
    assert nvda_route["sub_queries"][0]["company"] == "nvidia"


def test_reranker_snippet_and_fiscal_year_scoring():
    # Build a chunk where the target numeric row appears well past character 300
    filler = "\n".join([
        "Company: MICROSOFT | Filing: FY2025 10-K | Section: MDA",
        "General discussion of enterprise cloud infrastructure, productivity software, and long-term capital allocation trends across global commercial regions and customer segments.",
        "Additional qualitative commentary covering multi-year commercial bookings, partner ecosystem investments, and datacenter capacity expansion initiatives.",
        "Further narrative regarding foreign currency headwinds and general administrative expense discipline across operating groups.",
        "| Metric | FY2025 | FY2024 |",
        "| Microsoft Cloud Revenue | $168.9 billion | $137.7 billion |",
        "| Diluted Earnings Per Share | $13.64 | $11.80 |",
    ])
    assert filler.index("$168.9 billion") > 350

    snippet = extract_rerank_snippet(
        "What was Microsoft's total cloud revenue in FY2025?",
        filler,
        max_chars=420,
    )
    assert "$168.9 billion" in snippet

    chunk_fy25 = {
        "company": "microsoft",
        "section": "mda",
        "fiscal_year": "FY2025",
        "text": "Microsoft Cloud revenue increased 23% to $168.9 billion in FY2025.",
    }
    chunk_fy23 = {
        "company": "microsoft",
        "section": "mda",
        "fiscal_year": "FY2023",
        "text": "Microsoft Cloud revenue increased to $111.6 billion in FY2023.",
    }

    s25 = compute_hybrid_lexical_score("What was Microsoft Cloud revenue in FY2025?", chunk_fy25, rrf_rank=1)
    s23 = compute_hybrid_lexical_score("What was Microsoft Cloud revenue in FY2025?", chunk_fy23, rrf_rank=0)
    assert s25 > s23

    reranker = Reranker(use_llm=False)
    ranked = reranker.rerank(
        "What was Microsoft Cloud revenue in FY2025?",
        [chunk_fy23, chunk_fy25],
        top_k=2,
    )
    assert ranked[0]["fiscal_year"] == "FY2025"


def test_citation_grounding_validator():
    chunks_used = [
        {"company": "google", "section": "financials", "chunk_index": 12, "text": "Operating income $129,039M"},
        {"company": "microsoft", "section": "mda", "chunk_index": 42, "text": "Cloud revenue $168.9B"},
    ]
    raw_answer = (
        "Google reported operating income of $129,039 million [google | financials | chunk_12] "
        "[company | section | chunk_216], while Microsoft Cloud reached $168.9 billion "
        "[microsoft | item_7_mda | chunk_42] [apple | financials | chunk_999]."
    )

    parsed = parse_citations(raw_answer)
    # Literal placeholder [company | section | chunk_216] is excluded even at parse stage
    assert all(c["company"] != "company" for c in parsed)

    grounding = validate_and_ground_citations(raw_answer, chunks_used)
    assert "[company | section | chunk_216]" not in grounding["cleaned_answer"]
    assert "[apple | financials | chunk_999]" not in grounding["cleaned_answer"]
    assert "[google | financials | chunk_12]" in grounding["cleaned_answer"]
    # Section prefix item_7_mda normalized to canonical mda because (microsoft, 42) matches
    assert "[microsoft | mda | chunk_42]" in grounding["cleaned_answer"]
    assert len(grounding["verified_citations"]) == 2
    assert len(grounding["rejected_citations"]) == 2
    assert grounding["citation_grounding_rate"] == 0.5


def test_in_memory_qdrant_hybrid_rrf_search():
    qm = QdrantManager(collection_name="test_financial_docs", qdrant_path=":memory:")
    corpus = [
        "Company: AMAZON | Filing: FY2025 10-K | Section: MDA\n\nAWS revenue grew 20% year-over-year to $129 billion in FY2025.",
        "Company: JPMORGAN | Filing: FY2023 10-K | Section: FINANCIALS\n\nGoodwill impairment testing concluded goodwill was not impaired as of December 31, 2023.",
        "Company: APPLE | Filing: FY2024 10-K | Section: MDA\n\nServices net sales were $96,169 million in FY2024.",
    ]
    qm.init_bm25(corpus)

    rng = np.random.default_rng(42)
    vecs = [rng.normal(size=EMBEDDING_DIM) for _ in range(3)]
    vecs = [(v / np.linalg.norm(v)).tolist() for v in vecs]

    docs = [
        {
            "text": corpus[0],
            "company": "amazon",
            "section": "mda",
            "doc_type": "10-K",
            "fiscal_year": "FY2025",
            "chunk_index": 0,
            "source_file": "Amazon_10K.pdf",
            "embedding": vecs[0],
            "sparse_vector": qm.build_bm25_sparse_vector(corpus[0], corpus),
        },
        {
            "text": corpus[1],
            "company": "jpmorgan",
            "section": "financials",
            "doc_type": "10-K",
            "fiscal_year": "FY2023",
            "chunk_index": 1,
            "source_file": "JPM_10K.pdf",
            "embedding": vecs[1],
            "sparse_vector": qm.build_bm25_sparse_vector(corpus[1], corpus),
        },
        {
            "text": corpus[2],
            "company": "apple",
            "section": "mda",
            "doc_type": "10-K",
            "fiscal_year": "FY2024",
            "chunk_index": 2,
            "source_file": "Apple_10K.pdf",
            "embedding": vecs[2],
            "sparse_vector": qm.build_bm25_sparse_vector(corpus[2], corpus),
        },
    ]
    qm.insert_documents(docs)
    assert qm.get_stats()["total_points"] == 3

    query_text = "goodwill impairment testing not impaired"
    q_sparse = qm.build_bm25_sparse_vector(query_text, corpus)
    hits = qm.hybrid_search(
        query_text=query_text,
        query_embedding=vecs[1],
        sparse_vector=q_sparse,
        filters={"company": "jpmorgan"},
        top_k=2,
    )
    assert len(hits) == 1
    assert hits[0]["company"] == "jpmorgan"
    assert hits[0]["fiscal_year"] == "FY2023"
    assert "rrf_score" in hits[0]


def test_golden_dataset_50_qa_integrity():
    import json
    from config import DEFAULT_COMPANIES, PROJECT_ROOT

    golden_path = PROJECT_ROOT / "eval" / "golden_dataset.json"
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    assert len(data) == 50

    seen_questions = set()
    covered_companies = set()
    categories = set()
    for item in data:
        assert item["question"] not in seen_questions
        seen_questions.add(item["question"])
        assert item["ground_truth"].strip()
        assert item["expected_terms"] and len(item["expected_terms"]) >= 1
        categories.add(item["category"])
        for comp in item["company"].split(","):
            covered_companies.add(comp.strip().lower())

    assert set(DEFAULT_COMPANIES) <= covered_companies
    assert categories == {
        "single_company_factual",
        "financial_metric",
        "risk_factor",
        "cross_company_comparative",
    }

