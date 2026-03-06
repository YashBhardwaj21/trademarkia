"""
scripts/preprocess.py
Phase 1 — Data Cleaning Pipeline

Sub-phase 1b: Raw file loader
  - Walk --raw_dir category subdirectories
  - Read each post file (UTF-8 with latin-1 fallback)
  - Count and log totals per category

No third-party imports. Stdlib only.

Usage:
    python scripts/preprocess.py --raw_dir data/raw/20_newsgroups --data_dir data/full
    python scripts/preprocess.py --raw_dir data/raw/mini_newsgroups --data_dir data/mini
"""

import argparse
import logging
import sys
from pathlib import Path


# ── Logging ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


# ── Argparse ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Clean and deduplicate a raw 20-Newsgroups directory."
    )
    p.add_argument(
        "--raw_dir",
        required=True,
        help="Root directory with one sub-folder per newsgroup category.",
    )
    p.add_argument(
        "--data_dir",
        required=True,
        help="Output directory. clean_docs.json will be written here.",
    )
    return p.parse_args()


# ── Sub-phase 1b: Raw file loader ─────────────────────────────────────────────

def read_raw_post(filepath: Path) -> str:
    """Read a single raw post file. Falls back to latin-1 on UTF-8 decode error."""
    try:
        return filepath.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return filepath.read_text(encoding="latin-1", errors="replace")


def load_raw_corpus(raw_dir: Path) -> list[dict]:
    """
    Walk raw_dir. Each immediate child directory is a newsgroup category.
    Each file inside that directory is one raw post.

    Returns a list of dicts: {raw_text, category}
    """
    corpus: list[dict] = []
    category_counts: dict[str, int] = {}

    for category_path in sorted(raw_dir.iterdir()):
        if not category_path.is_dir():
            continue

        category = category_path.name
        count = 0

        for post_file in sorted(category_path.iterdir()):
            if post_file.is_file():
                raw_text = read_raw_post(post_file)
                corpus.append({"raw_text": raw_text, "category": category})
                count += 1

        category_counts[category] = count

    total = sum(category_counts.values())
    log.info("Loaded %d raw documents across %d categories:", total, len(category_counts))
    for cat, cnt in sorted(category_counts.items()):
        log.info("  %-35s  %d", cat, cnt)

    return corpus


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    raw_dir  = Path(args.raw_dir)
    data_dir = Path(args.data_dir)

    if not raw_dir.is_dir():
        log.error("--raw_dir not found: %s", raw_dir)
        sys.exit(1)

    data_dir.mkdir(parents=True, exist_ok=True)

    log.info("raw_dir  : %s", raw_dir.resolve())
    log.info("data_dir : %s", data_dir.resolve())

    # Sub-phase 1b — load raw corpus
    corpus = load_raw_corpus(raw_dir)
    log.info("Sub-phase 1b complete — raw corpus loaded (%d docs).", len(corpus))


if __name__ == "__main__":
    main()

