---
title: FintelRAG
emoji: ⬡
colorFrom: blue
colorTo: slate
sdk: gradio
sdk_version: 4.44.0
app_file: app_gradio.py
pinned: false
---

# FintelRAG — Financial Document Intelligence Platform

> Privacy-first RAG system over SEC 10-K filings. Section-aware & table-preserving chunking, dynamic company query routing, hybrid BM25+dense retrieval with RRF fusion, hybrid LLM + lexical/fiscal-year reranking, and deterministic citation grounding — running locally over Qdrant and Ollama with zero cloud document storage.

---

## Before vs After — 50-Question SEC 10-K Benchmark (`eval/ragas_results.json`)

Evaluated across **50 filing-verified QA pairs** (`15` single-company factual, `13` financial metrics, `11` risk factors, `11` cross-company comparative) spanning **6 SEC 10-K filings** (`7,792` indexed chunks). Scored with a **120B primary LLM-as-judge** (`openai/gpt-oss-120b` with multi-bucket 429 failover) alongside **3 deterministic, judge-independent IR & grounding metrics**:

| Metric | Baseline (Dense-Only) | Upgraded (Full Pipeline) | Delta |
|---|---:|---:|---:|
| **Expected Term Recall @ 5** *(deterministic)* | `0.3717` | **`0.6350`** | **▲ +70.8%** |
| **Answer Term Accuracy** *(deterministic)* | `0.3167` | **`0.5383`** | **▲ +70.0%** |
| **Context Precision (AP@K)** *(120B judge)* | `0.3990` | **`0.6601`** | **▲ +65.4%** |
| **Context Recall** *(120B judge)* | `0.3977` | **`0.6433`** | **▲ +61.8%** |
| **Answer Relevancy** *(120B judge)* | `0.4170` | **`0.5860`** | **▲ +40.5%** |
| **Citation Grounding Rate** *(deterministic)* | `0.9693` | **`0.9760`** | **▲ +0.7%** |
| Faithfulness *(120B judge)* | `0.9142`* | `0.8108` | ▼ -11.3%* |
| Avg End-to-End Latency | `4.63s` | `12.42s` | `+7.79s` |

*\*Why baseline faithfulness appears higher while relevancy is low (`0.4170`):* Under our strict output contract, when dense-only retrieval misses the target table (`26/50` baseline queries scored `0.00` relevancy), the generator outputs `"Insufficient context to answer"` — an honest abstention with zero unsupported claims (`faithfulness = 1.00`) rather than a hallucinated figure. The upgraded pipeline retrieves and answers **+70.0%** more exact financial figures while holding **~0.90 faithfulness** across single-company factual (`0.894`) and risk-factor (`0.898`) queries and **97.6% verified inline citation grounding**.

### Category Breakdown (Upgraded Pipeline — 50 QA Pairs)

| Category | Count | Faithfulness | Context Precision | Context Recall | Term Recall @ 5 | Citation Grounding |
|---|---:|---:|---:|---:|---:|---:|
| **Risk factors** | 11 | `0.898` | `0.821` | `0.803` | `0.833` | `1.000` |
| **Single-company factual** | 15 | `0.894` | `0.606` | `0.606` | `0.633` | `0.933` |
| **Financial metrics** | 13 | `0.782` | `0.682` | `0.551` | `0.487` | `1.000` |
| **Cross-company comparative** | 11 | `0.644` | `0.547` | `0.644` | `0.614` | `0.982` |

---

## System Architecture

```
Query
  │
  ▼
Dynamic Regex Company Detection (~0 ms) ──▶ Auto-discovers all folders in data/ + ticker aliases
  │   (skips LLM router on ~70%+ single-company queries; falls back deterministically if offline)
  ▼
Parallel Company-Scoped Hybrid Search (ThreadPoolExecutor)
  ├── Dense pass    (nomic-embed-text-v1.5 768-dim via sentence-transformers, cosine)
  └── Sparse pass   (BM25Okapi token-level TF-IDF weights + possessive/FY query normalization)
       │
       ▼
  Reciprocal Rank Fusion (RRF, k=60, Cormack et al.) + Round-Robin Branch Interleaving
  │
  ▼
Hybrid LLM + Lexical/Fiscal-Year Reranker (top_k = 5, 1,200-char table-preserving snippets)
  ├── 75% Groq LLM joint relevance score
  └── 25% deterministic lexical + bigram + fiscal-year + numeric-table boost (100% fallback on 429)
  │
  ▼
Two-Tier Citation-Enforced Generation (with automatic Groq 429 ──▶ Gemini failover)
  ├── Single-company  ──▶ qwen/qwen3.8-27b
  └── Comparative     ──▶ openai/gpt-oss-120b (cross-company synthesis)
  │
  ▼
Deterministic Post-Generation Citation Validator (validate_and_ground_citations)
  └── Verifies every [company | section | chunk_N] against chunks_used & strips ungrounded tags
```

---

## Key Engineering Decisions

### 1. Section-Aware & Table-Preserving 10-K Chunking (`document_processor.py`)
Fixed-size character windows slice SEC financial statements mid-row, separating column headers (`Year Ended Dec 31, 2025 | 2024`) from line items (`Commercial Revenue | $2,073,159`). `DocumentProcessor` splits filings on SEC headers (`Item 1`, `1A`, `1C`, `7`, `7A`, `8`, `9A`), detects multi-column and PyMuPDF stacked numeric tables, keeps complete financial tables intact up to `MAX_TABLE_CHUNK_SIZE = 1500` chars (propagating table headers across row boundaries when larger), tags `[Financial Table | Years: ...]`, extracts cover-page fiscal years, and prefixes every chunk with `Company: ... | Filing: FY2025 10-K | Section: ...`.

### 2. Hybrid BM25 + Dense Retrieval with Reciprocal Rank Fusion (`qdrant_manager.py`)
Dense embeddings capture semantic paraphrases ("revenue grew" vs. "net sales increased") but dilute exact accounting terms (`CET1`, `AI Diffusion Rule`, `goodwill impairment`, `$168.9 billion`). Qdrant indexes both 768-dim `nomic-embed-text` dense vectors and vocabulary-indexed `BM25Okapi` sparse vectors (`32,632`-token global IDF vocabulary cached in `bm25_corpus.pkl` for `<1s` startup), normalized at query time for possessives (`Apple's → apple`) and fiscal-year prefixes (`FY2025 → 2025`), then merges rankings via scale-free RRF (`k=60`).

### 3. Table-Aware Hybrid Reranking (`reranker.py`)
Passing only the first 300 characters of a 1,000–1,500 character 10-K chunk to a reranker clips financial figures that appear below prose lead-ins, collapsing context recall. `extract_rerank_snippet` builds `1,200`-character line-prioritized snippets preserving table headers, fiscal years, and `$` / `%` rows past character 300, selects `RERANKER_TOP_K = 5` chunks, and blends `75%` LLM joint relevance scores with `25%` deterministic lexical/bigram/fiscal-year alignment (`compute_hybrid_lexical_score`) — doubling as a zero-latency fallback during API rate limits.

### 4. Dynamic Zero-Config Company Routing (`query_decomposition.py`)
Instead of a hardcoded company regex map, `discover_companies()` and `build_company_patterns()` dynamically scan `data/` subdirectories plus ticker/brand aliases (`AMZN`, `GOOGL`/`Alphabet`, `MSFT`, `AAPL`, `PLTR`, `JPM`). Dropping a new company's 10-K PDF into `data/<company>/` and running `python set_up.py` automatically makes it routable in `<1 ms` with zero code edits.

### 5. Deterministic Citation Grounding (`retrieval.py`)
Prompt rules alone cannot guarantee zero citation hallucinations: smaller LLMs occasionally copy literal prompt examples (`[company | section | chunk_216]`) or cite non-existent chunk numbers. `validate_and_ground_citations(answer, chunks_used)` parses every inline `[company | section | chunk_N]` tag post-generation, rejects literal placeholders and phantom `(company, section, chunk_index)` triples not present in `chunks_used`, normalizes minor section prefixes (`item_7_mda → mda`), and reports `citation_grounding_rate` (`97.6%` across the 50-QA benchmark).

---

## Indexed Corpus (`data/`)

| Company | Ticker | Filing | Fiscal Year | Indexed Chunks |
|---|---|---|---|---:|
| Palantir Technologies | `PLTR` | Form 10-K | `FY2025` | `1,004` |
| Alphabet / Google | `GOOGL` | Form 10-K | `FY2025` | `591` |
| Microsoft | `MSFT` | Form 10-K | `FY2025` | `888` |
| Apple | `AAPL` | Form 10-K | `FY2024` | `764` |
| Amazon | `AMZN` | Form 10-K | `FY2025` | `724` |
| JPMorgan Chase | `JPM` | Form 10-K | `FY2023` | `3,821` |
| **Total** | **6 Filings** | **SEC 10-K** | **FY2023–FY2025** | **`7,792`** |

---

## Quickstart & Testing

**Requirements:** Python 3.10+, `GROQ_API_KEY` (plus optional `GEMINI_API_KEY` failover) in `.env`. Dense embeddings run on CPU via `sentence-transformers` (`nomic-ai/nomic-embed-text-v1.5`).

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run offline unit & hybrid-retrieval test suite (7 tests, no API needed)
pytest -v

# 3. Index all 10-K PDFs in data/<company>/
python set_up.py

# 4. Launch Gradio or Streamlit analyst UI
python app_gradio.py
# or: streamlit run app.py
```

### Running the 50-Question Benchmark

```bash
# Full 50-QA Before-vs-After evaluation (LLM-judged + deterministic IR & citation grounding)
python eval/run_eval.py --mode both --groq --concurrency 3

# Fast deterministic retrieval & citation benchmark (no judge API tokens required)
python eval/run_eval.py --mode both --groq --retrieval-only

# Quick 5-question smoke test
python eval/run_eval.py --mode both --groq --quick
```

---

## Project Structure

```
FintelRAG/
├── app.py                     # Streamlit analyst dashboard
├── config.py                  # Model constants & dynamic company discovery
├── document_processor.py      # Section-aware & table-preserving 10-K chunker
├── embeddings.py              # Batch & single nomic-embed-text via local Ollama
├── qdrant_manager.py          # Thread-safe Qdrant dense + BM25 sparse RRF search
├── query_decomposition.py     # Dynamic regex + LLM multi-company query router
├── reranker.py                # 1,200-char table-aware LLM + lexical/FY reranker
├── retrieval.py               # Parallel RAG orchestration + deterministic citation validator
├── set_up.py                  # One-shot batch indexing & BM25 pickle builder
├── data/                      # 6 SEC 10-K PDFs (palantir, google, microsoft, apple, amazon, jpmorgan)
├── eval/
│   ├── golden_dataset.json    # 50 filing-verified QA pairs with expected_terms
│   ├── run_eval.py            # Multi-bucket 120B judge + deterministic IR evaluation runner
│   └── ragas_results.json     # Saved 50-question baseline vs upgraded results
├── tests/
│   └── test_fintelrag.py      # 7 offline unit & in-memory Qdrant RRF integration tests
└── .github/workflows/ci.yml   # Automated GitHub Actions pytest CI
```
