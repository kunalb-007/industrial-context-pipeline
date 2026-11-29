"""
ingestion/datasheet_parser.py

Parses equipment_datasheets.pdf into row-level chunks for the RAG retriever.
Uses pdfplumber (replaces pymupdf4llm).

pdfplumber extracts actual table cell data as structured lists — no markdown
pipe parsing needed. Each table row becomes one chunk directly.

Each chunk is a dict:
    {
        "text":   str,   # pipe-joined cell values, e.g. "E-101A | HEAT_EXCHANGER | ..."
        "page":   int,   # 1-indexed page number
        "source": str,   # filename
        "type":   str,   # "table_row" | "section_header"
    }

Expected output: ~25-35 chunks from a 3-page, 6-table PDF.
"""

from pathlib import Path
import pdfplumber


def parse_datasheet(pdf_path: str) -> list[dict]:
    """
    Parse a PDF into row-level chunks using pdfplumber table extraction.

    Strategy:
      - For each page, extract all tables via pdfplumber.
      - Each non-header, non-empty table row → one chunk (type="table_row").
      - Also capture page-level text lines that look like section titles
        (non-empty, not part of a table) → type="section_header".

    pdfplumber returns table rows as list[list[str | None]].
    We skip the first row of each table (header) and any row where
    all cells are None or empty.

    Returns list of chunk dicts, one per retrievable unit.
    """
    source = Path(pdf_path).name
    chunks: list[dict] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_num = page.page_number  # 1-indexed already in pdfplumber

            # ── Extract table rows ────────────────────────────────────────
            tables = page.extract_tables()
            # Collect the bounding boxes of all table rows so we can
            # exclude them when scanning for section headers in raw text
            table_row_texts: set[str] = set()

            for table in tables:
                if not table:
                    continue
                # Skip the first row — it's the header
                for row in table[1:]:
                    if row is None:
                        continue
                    # Clean cells: replace None with "", strip whitespace
                    cells = [str(c).strip() if c is not None else "" for c in row]
                    # Skip entirely empty rows
                    if not any(cells):
                        continue
                    text = " | ".join(c for c in cells if c)
                    if not text:
                        continue
                    chunks.append({
                        "text":   text,
                        "page":   page_num,
                        "source": source,
                        "type":   "table_row",
                    })
                    table_row_texts.add(text)

            # ── Extract section headers from raw page text ─────────────────
            # These are lines like "Page 1 — Equipment Register" or
            # "Table 1.1 — Equipment List (CDU-1 Preheat)" that appear
            # above tables. They improve BM25 recall on broad queries.
            raw_text = page.extract_text() or ""
            for line in raw_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                # Keep lines that look like titles (contain "—", "Table", "Page",
                # or are short capitalised phrases) but are not table data rows
                is_title = (
                        "—" in line
                        or line.startswith("Table")
                        or line.startswith("Page")
                        or (len(line) < 80 and line[0].isupper() and "|" not in line)
                )
                # Skip if this line is already captured as a table row
                already_captured = any(line in t for t in table_row_texts)
                if is_title and not already_captured:
                    chunks.append({
                        "text":   line,
                        "page":   page_num,
                        "source": source,
                        "type":   "section_header",
                    })

    return chunks


def print_chunks(chunks: list[dict]) -> None:
    """Debug helper — prints all chunks with page and type."""
    print(f"\n{'='*60}")
    print(f"Total chunks: {len(chunks)}")
    print(f"{'='*60}")
    for i, c in enumerate(chunks):
        print(f"[{i:02d}] p{c['page']} {c['type']:<16} {c['text'][:90]}")
    print()


if __name__ == "__main__":
    import sys
    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/equipment_datasheets.pdf"
    chunks = parse_datasheet(pdf)
    print_chunks(chunks)

    # Verify all 8 equipment IDs appear in at least one chunk
    eq_ids = ["E-101A", "E-101B", "P-201A", "P-201B", "FCV-301", "V-401", "PSV-401", "LV-501"]
    found = {eq: any(eq in c["text"] for c in chunks) for eq in eq_ids}
    print("Equipment ID coverage:")
    for eq, ok in found.items():
        print(f"  {'✓' if ok else '✗'} {eq}")

    pages_seen = {c["page"] for c in chunks}
    print(f"\nPages represented: {sorted(pages_seen)}")
    print(f"Expected pages: [1, 2, 3]")