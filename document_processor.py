import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COMPANY_LIST,
    DATA_DIR,
    MAX_TABLE_CHUNK_SIZE,
    MIN_CHUNK_LENGTH,
    TENK_SECTION_PATTERNS,
    discover_companies,
    resolve_data_dir,
)

# Regex patterns for 10-K table detection
_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_MULTI_NUM_ROW_RE = re.compile(
    r"(?:[\$\(]?\b\d{1,3}(?:,\d{3})+(?:\.\d+)?[\)\%]?|"
    r"[\$\(]\d+(?:\.\d+)?[\)\%]?|"
    r"\b\d+\.\d+%?)"
)
_ALIGNED_COL_RE = re.compile(
    r"\S.*(?:\t|\s{2,})[\$\(]?\d[\d,\.]*[\)\%]?(?:\s|$)"
)
_STACKED_CELL_RE = re.compile(
    r"^\s*(?:\$|\(?[\$\-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?%?|[—–\-])\s*$"
)
_TABLE_HEADER_HINT_RE = re.compile(
    r"(?:\(\s*in\s+(?:millions|thousands|billions)[^)]*\)|"
    r"(?:year|years|three\s+months|twelve\s+months)\s+ended\b|"
    r"as\s+of\s+(?:december|september|june|march)\b|"
    r"\b20\d{2}\s+20\d{2}\b)",
    re.IGNORECASE,
)


class DocumentProcessor:
    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        max_table_chunk_size: Optional[int] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if max_table_chunk_size is not None:
            self.max_table_chunk_size = max_table_chunk_size
        elif chunk_size == CHUNK_SIZE:
            self.max_table_chunk_size = MAX_TABLE_CHUNK_SIZE
        else:
            self.max_table_chunk_size = max(int(chunk_size * 1.5), chunk_size)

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
                if filename.endswith(".txt"):
                    filepath = os.path.join(dept_path, filename)

                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()

                    metadata = self._extract_metadata(content, filename, department)

                    documents.append({
                        "content": content,
                        "metadata": metadata,
                        "source_file": filename,
                    })

        print(f"✅ Loaded {len(documents)} documents")
        return documents

    def _extract_metadata(self, content: str, filename: str, department: str) -> Dict[str, str]:
        """Extract metadata from document content and filename"""
        metadata = {
            "department": department.capitalize(),
            "doc_type": "Guide",
            "created_date": "2024-01-01",
            "source_file": filename,
        }

        doc_type_patterns = {
            "Policy": r"(policy|policies)",
            "SOP": r"(sop|standard operating procedure|procedure)",
            "Guide": r"(guide|guidelines|guideline)",
            "FAQ": r"(faq|frequently asked questions)",
        }

        content_lower = content.lower()
        for doc_type, pattern in doc_type_patterns.items():
            if re.search(pattern, content_lower) or re.search(pattern, filename.lower()):
                metadata["doc_type"] = doc_type
                break

        date_match = re.search(
            r"(Date|Effective Date):\s*(\d{4}-\d{2}-\d{2}|\w+\s+\d{1,2},?\s+\d{4})",
            content,
        )
        if date_match:
            date_str = date_match.group(2)
            try:
                if re.match(r"\w+\s+\d{1,2},?\s+\d{4}", date_str):
                    parsed_date = datetime.strptime(date_str.replace(",", ""), "%B %d %Y")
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
                last_period = chunk_text.rfind(".")
                last_newline = chunk_text.rfind("\n")
                break_point = max(last_period, last_newline)

                if break_point > self.chunk_size * 0.7:
                    chunk_text = chunk_text[: break_point + 1]
                    end = start + break_point + 1

            chunk_text = chunk_text.strip()

            if len(chunk_text) > MIN_CHUNK_LENGTH:
                chunks.append({
                    "text": chunk_text,
                    "department": metadata["department"],
                    "doc_type": metadata["doc_type"],
                    "created_date": metadata["created_date"],
                    "source_file": source_file,
                    "chunk_id": chunk_id,
                })
                chunk_id += 1

            start = end - self.chunk_overlap
            if start >= len(content):
                break

        return chunks

    # ── Fiscal year & metadata helpers ────────────────────────────────────────

    @staticmethod
    def _extract_fiscal_year(text: str, filename: str = "") -> str:
        """Infer fiscal year (e.g. 'FY2025') from SEC 10-K cover page or filename."""
        head = text[:12000] if text else ""

        # 1. Standard SEC cover line: "For the fiscal year ended <Month Day, YYYY>"
        m = re.search(
            r"for\s+the\s+fiscal\s+year\s+ended[\s\S]{0,100}?\b(20\d{2})\b",
            head,
            re.IGNORECASE,
        )
        if m:
            return f"FY{m.group(1)}"

        # 2. Spaced or normal Annual Report cover (e.g., "ANNUAL REPORT 2 0 2 5" or "2025 Annual Report")
        m_spaced = re.search(
            r"annual\s+report\s+2\s*0\s*(\d)\s*(\d)",
            head[:4000],
            re.IGNORECASE,
        )
        if m_spaced:
            return f"FY20{m_spaced.group(1)}{m_spaced.group(2)}"

        # 3. Filename patterns: "FY25", "2025 FY", "2024"
        if filename:
            m_fy = re.search(r"fy\s*['’]?(\d{2,4})", filename, re.IGNORECASE)
            if m_fy:
                yr = m_fy.group(1)
                return f"FY{yr}" if len(yr) == 4 else f"FY20{yr}"
            m_yr = re.search(r"\b(20\d{2})\b", filename)
            if m_yr:
                return f"FY{m_yr.group(1)}"

        return ""

    # ── 10-K section-aware & table-preserving chunker ─────────────────────────

    def chunk_by_section(
        self,
        text: str,
        metadata: Dict[str, str],
    ) -> List[Dict[str, Any]]:
        company = metadata["company"].strip().lower()
        source_file = metadata.get("source_file", "")
        fiscal_year = metadata.get("fiscal_year") or self._extract_fiscal_year(text, source_file)
        filing_label = f"{fiscal_year} 10-K" if fiscal_year else "10-K"

        sections = self._split_into_sections(text)
        chunks: List[Dict[str, Any]] = []
        global_chunk_index = 0

        for section_name, section_text in sections:
            section_chunks = self._slide_window(section_text)
            for chunk_text in section_chunks:
                is_table_chunk = chunk_text.startswith("[Financial Table")
                min_len = min(60, MIN_CHUNK_LENGTH) if is_table_chunk else MIN_CHUNK_LENGTH
                if len(chunk_text) < min_len:
                    continue

                header = (
                    f"Company: {company.upper()} | "
                    f"Filing: {filing_label} | "
                    f"Section: {section_name.upper()}\n\n"
                )
                chunks.append({
                    "text":        header + chunk_text,
                    "company":     company,
                    "section":     section_name,
                    "doc_type":    "10-K",
                    "fiscal_year": fiscal_year,
                    "chunk_index": global_chunk_index,
                    "source_file": source_file,
                })
                global_chunk_index += 1

        print(f"  → {company} ({filing_label}) | {len(sections)} sections | {len(chunks)} chunks")
        return chunks

    def _split_into_sections(self, text: str) -> List[tuple]:
        hits: List[tuple] = []  # (start_pos, section_label)

        for pattern, label in TENK_SECTION_PATTERNS:
            for m in pattern.finditer(text):
                hits.append((m.start(), label))

        if not hits:
            return [("general", text)]

        hits.sort(key=lambda x: x[0])

        deduped: List[tuple] = []
        seen_positions = set()
        for pos, label in hits:
            if pos not in seen_positions:
                deduped.append((pos, label))
                seen_positions.add(pos)

        sections: List[tuple] = []
        for i, (pos, label) in enumerate(deduped):
            end = deduped[i + 1][0] if i + 1 < len(deduped) else len(text)
            section_text = text[pos:end].strip()
            if section_text:
                sections.append((label, section_text))

        if deduped[0][0] > 0:
            preamble = text[: deduped[0][0]].strip()
            if preamble:
                sections.insert(0, ("preamble", preamble))

        return sections

    # ── Table detection & preservation helpers ────────────────────────────────

    @staticmethod
    def _is_table_row(line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False

        # 1. Markdown / pipe table row or separator
        if _PIPE_ROW_RE.match(stripped) or stripped.count("|") >= 2:
            return True

        # 2. Table unit / fiscal column headers
        if _TABLE_HEADER_HINT_RE.search(stripped) and len(stripped) <= 140:
            return True

        # 3. Space/tab-aligned financial statement row (label + 2+ spaces + number)
        if _ALIGNED_COL_RE.search(line) and len(stripped) <= 180:
            return True

        # 4. Multi-number comparative line item (e.g., "Total revenue $281,724 $245,122")
        if len(stripped) <= 180 and len(_MULTI_NUM_ROW_RE.findall(stripped)) >= 2:
            # Exclude prose sentences that happen to contain two numbers
            if not re.search(r"\b(because|however|although|which|where|during\s+the\s+year\s+we)\b", stripped, re.IGNORECASE):
                if not stripped.endswith(".") or re.search(r"\d\.$", stripped):
                    return True

        return False

    def _segment_text_blocks(self, text: str) -> List[Tuple[str, List[str]]]:
        """Partition section text into ('prose', lines) and ('table', lines) blocks."""
        lines = text.splitlines()
        n = len(lines)
        if n == 0:
            return []

        # Pre-mark lines that belong to structured tables (including PyMuPDF stacked cells)
        is_tbl = [self._is_table_row(line) for line in lines]

        # Detect PyMuPDF stacked cell runs (>= 3 numeric cell lines within a 6-line window)
        stacked = [bool(_STACKED_CELL_RE.match(line)) for line in lines]
        for i in range(n):
            if stacked[i]:
                window_hits = sum(stacked[max(0, i - 2): min(n, i + 4)])
                if window_hits >= 2:
                    is_tbl[i] = True
                    # Include immediate row label line preceding stacked numeric cells
                    if i > 0 and lines[i - 1].strip() and len(lines[i - 1].strip()) <= 80:
                        is_tbl[i - 1] = True

        # Bridge single sub-header or blank line between two table rows (e.g. "Earnings per share:")
        for i in range(1, n - 1):
            if not is_tbl[i]:
                stripped = lines[i].strip()
                if len(stripped) <= 80 and is_tbl[i - 1] and (
                    is_tbl[i + 1] or (i + 2 < n and not stripped and is_tbl[i + 2])
                ):
                    is_tbl[i] = True

        # Pull in a concise title/header line immediately above a multi-row table
        for i in range(1, n):
            if is_tbl[i] and not is_tbl[i - 1]:
                prev = lines[i - 1].strip()
                table_run = sum(is_tbl[i: min(n, i + 4)])
                if table_run >= 2 and 0 < len(prev) <= 100 and not prev.endswith("."):
                    is_tbl[i - 1] = True

        segments: List[Tuple[str, List[str]]] = []
        idx = 0
        while idx < n:
            kind = "table" if is_tbl[idx] else "prose"
            start = idx
            while idx < n and ("table" if is_tbl[idx] else "prose") == kind:
                idx += 1
            block_lines = lines[start:idx]
            # Require at least 2 non-empty lines to treat as a standalone table block
            non_empty = [ln for ln in block_lines if ln.strip()]
            if kind == "table" and len(non_empty) < 2:
                kind = "prose"
            if segments and segments[-1][0] == kind:
                segments[-1][1].extend(block_lines)
            else:
                segments.append((kind, list(block_lines)))

        return segments

    @staticmethod
    def _tag_financial_table(chunk: str, force: bool = False) -> str:
        chunk = chunk.strip()
        if not chunk:
            return ""
        if chunk.startswith("[Financial Table"):
            return chunk
        has_numeric_pattern = bool(
            re.search(r"\$[\d,]+.*\$[\d,]+|\b\d{3,}[\s,]+\d{3,}\b", chunk, re.DOTALL)
            or (force and re.search(r"\d", chunk))
        )
        if has_numeric_pattern:
            years = re.findall(r"\b(20\d{2})\b", chunk)
            year_str = " / ".join(sorted(set(years), reverse=True)) if years else ""
            return f"[Financial Table{' | Years: ' + year_str if year_str else ''}]\n{chunk}"
        return chunk

    def _slide_prose_window(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []

        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            if end < len(text):
                for sep in ("\n\n", "\n", ". ", " "):
                    bp = chunk.rfind(sep)
                    if bp > self.chunk_size * 0.6:
                        chunk = chunk[: bp + len(sep)]
                        end = start + len(chunk)
                        break

            chunk = chunk.strip()
            if chunk:
                chunks.append(self._tag_financial_table(chunk))

            if end >= len(text):
                break
            next_start = end - self.chunk_overlap
            start = next_start if next_start > start else end

        return chunks

    def _chunk_table_lines(self, table_lines: List[str]) -> List[str]:
        """Keep financial tables intact up to max_table_chunk_size; otherwise split strictly on rows and propagate table headers."""
        clean_lines = [ln.rstrip() for ln in table_lines if ln.strip() or ln == ""]
        table_text = "\n".join(clean_lines).strip()
        if not table_text:
            return []

        if len(table_text) <= self.max_table_chunk_size:
            return [self._tag_financial_table(table_text, force=True)]

        # Extract top 1-2 header rows (pipe header + divider, or units/year header) to repeat across slices
        non_empty = [ln for ln in clean_lines if ln.strip()]
        header_rows: List[str] = []
        if len(non_empty) >= 3:
            if _PIPE_ROW_RE.match(non_empty[0].strip()) and set(non_empty[1].strip()) <= set("|-: "):
                header_rows = [non_empty[0], non_empty[1]]
            else:
                for candidate in non_empty[:2]:
                    if _TABLE_HEADER_HINT_RE.search(candidate) or not re.search(r"\$\s*\d", candidate):
                        header_rows.append(candidate)
                    else:
                        break

        header_prefix = "\n".join(header_rows)
        body_start = 0
        if header_rows:
            # Advance past header rows in clean_lines
            matched = 0
            for idx, ln in enumerate(clean_lines):
                if matched < len(header_rows) and ln.strip() == header_rows[matched].strip():
                    matched += 1
                    body_start = idx + 1
                elif matched == len(header_rows):
                    break

        chunks: List[str] = []
        current_rows: List[str] = list(header_rows)
        current_len = len(header_prefix)

        for row in clean_lines[body_start:]:
            row_cost = len(row) + (1 if current_rows else 0)
            if (
                len(current_rows) > len(header_rows)
                and current_len + row_cost > self.max_table_chunk_size
            ):
                chunks.append(self._tag_financial_table("\n".join(current_rows), force=True))
                current_rows = list(header_rows)
                current_len = len(header_prefix)

            current_rows.append(row)
            current_len += row_cost

        if len(current_rows) > len(header_rows) or not chunks:
            chunks.append(self._tag_financial_table("\n".join(current_rows), force=True))

        return chunks

    def _slide_window(self, text: str) -> List[str]:
        segments = self._segment_text_blocks(text)
        if not segments:
            return []

        # Fast path when no multi-row table blocks are present
        if all(kind == "prose" for kind, _ in segments):
            return self._slide_prose_window(text)

        chunks: List[str] = []
        prose_buffer: List[str] = []

        for kind, seg_lines in segments:
            if kind == "prose":
                prose_buffer.extend(seg_lines)
                continue

            # Encountered a table block
            table_text = "\n".join(seg_lines).strip()
            buffered_prose = "\n".join(prose_buffer).strip()

            # If a short introductory lead-in + full table fits cleanly, keep them together
            if (
                buffered_prose
                and len(buffered_prose) <= int(self.chunk_size * 0.45)
                and len(buffered_prose) + 2 + len(table_text) <= self.max_table_chunk_size
            ):
                combined = f"{buffered_prose}\n\n{table_text}"
                chunks.append(self._tag_financial_table(combined, force=True))
                prose_buffer = []
            else:
                if buffered_prose:
                    chunks.extend(self._slide_prose_window(buffered_prose))
                    prose_buffer = []
                chunks.extend(self._chunk_table_lines(seg_lines))

        if prose_buffer:
            remaining = "\n".join(prose_buffer).strip()
            if remaining:
                chunks.extend(self._slide_prose_window(remaining))

        return chunks

    # ── 10-K file loader (case-insensitive & dynamic company discovery) ───────

    def load_tenk_documents(self, data_dir: str = DATA_DIR) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        resolved_root = resolve_data_dir(data_dir)
        if not resolved_root.exists():
            print(f"⚠️  {resolved_root} not found — skipping")
            return documents

        # Map lowercase canonical company names to actual directory Paths on disk
        dir_map: Dict[str, Path] = {
            p.name.strip().lower(): p
            for p in resolved_root.iterdir()
            if p.is_dir() and not p.name.startswith((".", "_"))
        }

        target_companies = discover_companies(str(resolved_root), include_defaults=True)

        for company in target_companies:
            company_path = dir_map.get(company.lower())
            if company_path is None or not company_path.exists():
                continue

            for pdf_path in sorted(company_path.iterdir(), key=lambda p: p.name.lower()):
                if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
                    continue

                text = self._extract_pdf_text(str(pdf_path))
                if not text:
                    print(f"⚠️  Could not extract text from {pdf_path}")
                    continue

                fiscal_year = self._extract_fiscal_year(text, pdf_path.name)
                documents.append({
                    "text": text,
                    "metadata": {
                        "company": company.lower(),
                        "source_file": pdf_path.name,
                        "fiscal_year": fiscal_year,
                    },
                })
                fy_note = f", {fiscal_year}" if fiscal_year else ""
                print(f"✅ Loaded [{company.lower()}{fy_note}] {pdf_path.name} ({len(text):,} chars)")

        return documents

    def _extract_pdf_text(self, filepath: str) -> str:
        try:
            try:
                import pymupdf as fitz  # PyMuPDF >= 1.24 (avoids fitz deprecation warning)
            except ImportError:
                import fitz  # legacy PyMuPDF
            doc = fitz.open(filepath)
            pages = [page.get_text() for page in doc]
            doc.close()
            return "\n".join(pages)
        except ImportError:
            pass

        try:
            from pypdf import PdfReader
            reader = PdfReader(filepath)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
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
        """Load 10-K PDFs and chunk them with section & table awareness"""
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
        print(
            f"  company={s['company']}  section={s['section']}  "
            f"fiscal_year={s.get('fiscal_year')}  chunk_index={s['chunk_index']}"
        )
        print(f"  {s['text'][:200]}...")
