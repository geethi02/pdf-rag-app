"""Build the vector index from the command line.

    python -m scripts.ingest                    # index PDF_PATH if empty
    python -m scripts.ingest --force            # rebuild from scratch
    python -m scripts.ingest --pdf data/x.pdf   # index a different file
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest import ingest_pdf  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index a PDF into Chroma.")
    parser.add_argument("--pdf", default=None, help="Path to the PDF (default: PDF_PATH).")
    parser.add_argument("--force", action="store_true", help="Rebuild the index.")
    args = parser.parse_args()

    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    result = ingest_pdf(args.pdf, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
