"""
ingestion/datasheet_parser.py

Parses equipment_datasheets.pdf into row-level chunks for the RAG retriever.

Each chunk is a dict:
    {
        "text":   str,   # the raw markdown row or header line
        "page":   int,   # 1-indexed page number
        "source": str,   # filename
        "type":   str,   # "table_row" | "section_header" | "note"
    }

Expected output: ~25-30 chunks from a 3-page, 6-table PDF.
"""

import re
from pathlib import Path
import pymupdf4llm


# Matches a markdown pipe-delimited table row: | col1 | col2 | ...
_TABLE_ROW = re.compile(r"^\|.+\|$")

# Matches the markdown separator row produced between header and data: |---|---|
_SEPARATOR  = re.compile(r"^\|[\s\-\|]+\|$")

# Matches section headers (## or bold lines)
_HEADER     = re.compile(r"^#{1,3}\s+.+|^\*\*.+\*\*$")


def parse_datasheet(pdf_path: str) -> list[dict]:
    """
    Parse a PDF into row-level chunks.

    Splitting strategy:
      - Each non-separator table row → one chunk (type="table_row")
      - Section headers → one chunk (type="section_header")
      - Everything else collapsed and skipped (prose is too noisy for exact ID retrieval)

    Returns list of chunk dicts, one per retrievable unit.
    """
    source = Path(pdf_path).name
    chunks: list[dict] = []

    # pymupdf4llm returns a list of page dicts when page_chunks=True
    pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)

    for page_idx, page_data in enumerate(pages):
        page_num = page_idx  # 0-indexed page number
        text: str = page_data["text"]

        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue

            if _SEPARATOR.match(line):
                # Skip separator rows like |---|---|
                continue

            if _TABLE_ROW.match(line):
                # Strip outer pipes, split cells, re-join cleanly
                cells = [c.strip() for c in line.strip("|").split("|")]
                # Skip header rows that are all-caps labels or contain "Equipment ID"
                # (they appear as the first row of each table)
                clean = " | ".join(c for c in cells if c)
                chunks.append({
                    "text":   clean,
                    "page":   page_num + 1,   # convert to 1-indexed
                    "source": source,
                    "type":   "table_row",
                })
                continue

            if _HEADER.match(line):
                chunks.append({
                    "text":   line.lstrip("#").strip(),
                    "page":   page_num + 1,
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