import os
import re
from typing import List, Dict, Any
from datetime import datetime
from pathlib import Path

from config import (
    CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LENGTH,
    TENK_SECTION_PATTERNS, DATA_DIR, COMPANY_LIST
)


class DocumentProcessor:
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ── Legacy loaders (kept for backward compatibility) ─────────────────────

    def load_documents(self, data_dir: str = "data") -> List[Dict[str, Any]]:
        """Load all documents from engineering and hr folders"""
        documents = []

        for department in ["engineering", "hr"]:
            dept_path = os.path.join(data_dir, department)

            if not os.path.exists(dept_path):
                print(f"⚠️  Warning: {dept_path} not found")
                continue

            for filename in os.listdir(dept_path):
                if filename.endswith('.txt'):
                    filepath = os.path.join(dept_path, filename)

                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()

                    metadata = self._extract_metadata(content, filename, department)

                    documents.append({
                        "content": content,
                        "metadata": metadata,
                        "source_file": filename
                    })

        print(f"✅ Loaded {len(documents)} documents")
        return documents

    def _extract_metadata(self, content: str, filename: str, department: str) -> Dict[str, str]:
        """Extract metadata from document content and filename"""
        metadata = {
            "department": department.capitalize(),
            "doc_type": "Guide",
            "created_date": "2024-01-01",
            "source_file": filename
        }

        doc_type_patterns = {
            "Policy": r"(policy|policies)",
            "SOP": r"(sop|standard operating procedure|procedure)",
            "Guide": r"(guide|guidelines|guideline)",
            "FAQ": r"(faq|frequently asked questions)"
        }

        content_lower = content.lower()
        for doc_type, pattern in doc_type_patterns.items():
            if re.search(pattern, content_lower) or re.search(pattern, filename.lower()):
                metadata["doc_type"] = doc_type
                break

        date_match = re.search(
            r"(Date|Effective Date):\s*(\d{4}-\d{2}-\d{2}|\w+\s+\d{1,2},?\s+\d{4})", content
        )
        if date_match:
            date_str = date_match.group(2)
            try:
                if re.match(r"\w+\s+\d{1,2},?\s+\d{4}", date_str):
                    parsed_date = datetime.strptime(date_str.replace(',', ''), "%B %d %Y")
                    metadata["created_date"] = parsed_date.strftime("%Y-%m-%d")
                else:
                    metadata["created_date"] = date_str
            except Exception:
                pass

        return metadata

    # ── Original chunker — preserved as fallback, do not remove ──────────────

    def chunk_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split document into overlapping chunks (original fixed-size logic)"""
        return self.chunk_fixed(document)

    def chunk_fixed(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        # Kept as fallback so non-10-K documents can still be indexed without
        # section awareness; calling code chooses which chunker to invoke.
        content = document["content"]
        metadata = document["metadata"]
        source_file = document["source_file"]

        chunks = []
        start = 0
        chunk_id = 0

        while start < len(content):
            end = start + self.chunk_size
            chunk_text = content[start:end]

            if end < len(content):
                last_period = chunk_text.rfind('.')
                last_newline = chunk_text.rfind('\n')
                break_point = max(last_period, last_newline)

                if break_point > self.chunk_size * 0.7:
                    chunk_text = chunk_text[:break_point + 1]
                    end = start + break_point + 1

            chunk_text = chunk_text.strip()

            if len(chunk_text) > MIN_CHUNK_LENGTH:
                chunks.append({
                    "text": chunk_text,
                    "department": metadata["department"],
                    "doc_type": metadata["doc_type"],
                    "created_date": metadata["created_date"],
                    "source_file": source_file,
                    "chunk_id": chunk_id
                })
                chunk_id += 1

            start = end - self.chunk_overlap
            if start >= len(content):
                break

        return chunks

    # ── 10-K section-aware chunker ────────────────────────────────────────────

    def chunk_by_section(
        self,
        text: str,
        metadata: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        # Splitting on section headers before character-chunking preserves
        # semantic coherence — a chunk will never span Risk Factors and MD&A,
        # which would make it rank for both but be useful for neither.
        sections = self._split_into_sections(text)
        chunks: List[Dict[str, Any]] = []
        global_chunk_index = 0

        for section_name, section_text in sections:
            section_chunks = self._slide_window(section_text)
            for chunk_text in section_chunks:
                if len(chunk_text) < MIN_CHUNK_LENGTH:
                    continue
                header = (
                    f"Company: {metadata['company'].upper()} | "
                    f"Section: {section_name.upper()} | "
                    f"Filing: 10-K\n\n"
                )
                chunks.append({
                    "text": header + chunk_text,
                    "company":     metadata["company"],
                    "section":     section_name,
                    "doc_type":    "10-K",
                    "chunk_index": global_chunk_index,
                    "source_file": metadata["source_file"],
                })
                global_chunk_index += 1

        print(f"  → {metadata['company']} | {len(sections)} sections | {len(chunks)} chunks")
        return chunks

    def _split_into_sections(self, text: str) -> List[tuple]:
        # Find all pattern match positions first, then slice between them so
        # we avoid re-scanning the full text once per pattern.
        hits: List[tuple] = []  # (start_pos, section_label)

        for pattern, label in TENK_SECTION_PATTERNS:
            for m in pattern.finditer(text):
                hits.append((m.start(), label))

        if not hits:
            # No section headers found — treat entire text as one unnamed section
            return [("general", text)]

        # Sort by position; when two patterns match at the same offset keep the
        # first one (list order = specificity order defined in config).
        hits.sort(key=lambda x: x[0])

        # Deduplicate overlapping matches at the same position
        deduped: List[tuple] = []
        seen_positions = set()
        for pos, label in hits:
            if pos not in seen_positions:
                deduped.append((pos, label))
                seen_positions.add(pos)

        # Slice text between consecutive hit positions
        sections: List[tuple] = []
        for i, (pos, label) in enumerate(deduped):
            end = deduped[i + 1][0] if i + 1 < len(deduped) else len(text)
            section_text = text[pos:end].strip()
            if section_text:
                sections.append((label, section_text))

        # Prepend any preamble before the first hit (cover page, TOC, etc.)
        if deduped[0][0] > 0:
            preamble = text[: deduped[0][0]].strip()
            if preamble:
                sections.insert(0, ("preamble", preamble))

        return sections

    def _slide_window(self, text: str) -> List[str]:
        # Standard sliding-window over a single section; overlap is smaller than
        # the old chunker (150 vs 200) because section boundaries already act as
        # hard context resets — less redundancy needed.
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            # Prefer breaking at a sentence boundary to avoid mid-sentence cuts
            if end < len(text):
                for sep in ('\n\n', '\n', '. ', ' '):
                    bp = chunk.rfind(sep)
                    if bp > self.chunk_size * 0.6:
                        chunk = chunk[: bp + len(sep)]
                        end = start + len(chunk)
                        break

            # After
            chunk = chunk.strip()
            if chunk:
                # Financial tables extracted by PyMuPDF come out as headerless number
                # sequences — prefixing tells the LLM and BM25 this is structured data,
                # reducing hallucination when the model tries to interpret raw digits.
                # In _slide_window(), replace current table detection line:
                if re.search(r'\$[\d,]+.*\$[\d,]+|\b\d{3,}[\s,]+\d{3,}\b', chunk):
                    years = re.findall(r'\b(20\d{2})\b', chunk)
                    year_str = " / ".join(sorted(set(years), reverse=True)) if years else ""
                    chunk = f"[Financial Table{' | Years: ' + year_str if year_str else ''}]\n" + chunk
                chunks.append(chunk)

            start = end - self.chunk_overlap
            if start >= len(text):
                break

        return chunks

    # ── 10-K file loader ──────────────────────────────────────────────────────

    def load_tenk_documents(self, data_dir: str = DATA_DIR) -> List[Dict[str, Any]]:
        # One folder per company under data/; company name is inferred from the
        # folder name so metadata is consistent regardless of PDF filename.
        documents = []

        for company in COMPANY_LIST:
            company_path = os.path.join(data_dir, company)
            if not os.path.exists(company_path):
                print(f"⚠️  {company_path} not found — skipping")
                continue

            for filename in os.listdir(company_path):
                if not filename.lower().endswith('.pdf'):
                    continue

                filepath = os.path.join(company_path, filename)
                text = self._extract_pdf_text(filepath)
                if not text:
                    print(f"⚠️  Could not extract text from {filepath}")
                    continue

                documents.append({
                    "text": text,
                    "metadata": {
                        "company": company,
                        "source_file": filename,
                    }
                })
                print(f"✅ Loaded {filename} ({len(text):,} chars)")

        return documents

    def _extract_pdf_text(self, filepath: str) -> str:
        # PyMuPDF (fitz) is the fastest pure-Python PDF extractor and handles
        # the multi-column layouts common in SEC filings better than pdfminer.
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(filepath)
            pages = [page.get_text() for page in doc]
            doc.close()
            return "\n".join(pages)
        except ImportError:
            pass

        # Fallback to pypdf if fitz isn't installed
        try:
            from pypdf import PdfReader
            reader = PdfReader(filepath)
            return "\n".join(
                page.extract_text() or "" for page in reader.pages
            )
        except Exception as e:
            print(f"  PDF extraction failed for {filepath}: {e}")
            return ""

    def process_all_documents(self, data_dir: str = "data") -> List[Dict[str, Any]]:
        """Load and chunk all documents (legacy path for non-10-K docs)"""
        documents = self.load_documents(data_dir)

        all_chunks = []
        for doc in documents:
            chunks = self.chunk_fixed(doc)
            all_chunks.extend(chunks)

        print(f"✅ Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks

    def process_tenk_documents(self, data_dir: str = DATA_DIR) -> List[Dict[str, Any]]:
        """Load 10-K PDFs and chunk them with section awareness"""
        documents = self.load_tenk_documents(data_dir)

        all_chunks = []
        for doc in documents:
            chunks = self.chunk_by_section(doc["text"], doc["metadata"])
            all_chunks.extend(chunks)

        print(f"\n✅ Total: {len(all_chunks)} chunks from {len(documents)} 10-K filings")
        return all_chunks


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    processor = DocumentProcessor()
    chunks = processor.process_tenk_documents()

    if chunks:
        from collections import Counter
        print("\nSection distribution:")
        for section, count in Counter(c["section"] for c in chunks).most_common():
            print(f"  {section:<30} {count}")

        print("\nSample chunk:")
        s = chunks[0]
        print(f"  company={s['company']}  section={s['section']}  "
              f"chunk_index={s['chunk_index']}")
        print(f"  {s['text'][:200]}...")