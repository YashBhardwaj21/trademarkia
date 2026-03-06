"""
scripts/preprocess.py
Phase 1 — Data Cleaning Pipeline

Sub-phase 1d: SHA-256 dedup + clean_docs.json output + final stats
  - SHA-256 of first 300 chars to detect cross-posted duplicates
  - Assign sequential doc IDs (doc_00001, doc_00002, …)
  - Write clean_docs.json to --data_dir
  - Log full per-step removal stats

No third-party imports. Stdlib only.

Usage:
    python scripts/preprocess.py --raw_dir data/raw/20_newsgroups --data_dir data/full
    python scripts/preprocess.py --raw_dir data/raw/mini_newsgroups --data_dir data/mini
"""

import argparse
import hashlib
import json
import logging
import re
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


# ── Sub-phase 1c: Cleaning pipeline ──────────────────────────────────────────

# Compiled once at module level for performance
_RE_RESIDUAL_HEADER = re.compile(
    r"^(From|Subject|Organization|Lines|NNTP-Posting-Host|"
    r"Message-ID|References|Date|Expires|Reply-To|Followup-To|"
    r"Distribution|Approved|Supersedes|Summary|Keywords|"
    r"Path|Xref|Archive-name|Alt-atheism-archive-name|"
    r"Last-modified|Version)\s*:",
    re.IGNORECASE,
)
_RE_URL   = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_EMAIL = re.compile(r"\S+@\S+\.\S+")
_RE_WS    = re.compile(r"\s+")


def _step1_strip_header_block(text: str) -> str:
    """Strip the RFC-822 header block — everything before the first blank line."""
    idx = text.find("\n\n")
    if idx == -1:
        return ""   # no body found
    return text[idx:].lstrip("\n")


def _step2_strip_residual_headers(text: str) -> str:
    """Drop lines that still look like header fields (From:, Subject:, …)."""
    lines = text.splitlines()
    return "\n".join(ln for ln in lines if not _RE_RESIDUAL_HEADER.match(ln))


def _step3_strip_quotes(text: str) -> str:
    """Drop Usenet quote-reply lines — lines that start with '>'."""
    lines = text.splitlines()
    return "\n".join(ln for ln in lines if not ln.lstrip().startswith(">"))


def _step4_strip_signature(text: str) -> str:
    """Truncate at the standard signature delimiter '--' on its own line."""
    for delim in ("\n--\n", "\n-- \n"):
        idx = text.find(delim)
        if idx != -1:
            return text[:idx]
    return text


def _step5_replace_urls(text: str) -> str:
    """Replace all URLs with the literal token <URL>."""
    return _RE_URL.sub("<URL>", text)


def _step6_replace_emails(text: str) -> str:
    """Replace all email addresses with the literal token <EMAIL>."""
    return _RE_EMAIL.sub("<EMAIL>", text)


def _step7_normalise_whitespace(text: str) -> str:
    """Collapse all whitespace runs to a single space and strip."""
    return _RE_WS.sub(" ", text).strip()


def _step8_is_long_enough(text: str, min_tokens: int = 50) -> bool:
    """Return False if the document has fewer than min_tokens words."""
    return len(text.split()) >= min_tokens


_RE_PGP_BEGIN = re.compile(r"-----BEGIN PGP", re.IGNORECASE)
_RE_PGP_SIGNED = re.compile(r"-----BEGIN PGP SIGNED MESSAGE-----", re.IGNORECASE)


def _step9_strip_pgp(text: str) -> str:
    """
    Step 9 — Strip PGP blocks entirely.

    Two cases handled:
    a) Signed messages: strip the header block between
       '-----BEGIN PGP SIGNED MESSAGE-----' and the first blank line after it,
       then strip from '-----BEGIN PGP SIGNATURE-----' onward.
    b) Encrypted / standalone blocks: truncate from '-----BEGIN PGP' onward.

    PGP base64 armour tokens ('mQGiBD...') are semantically meaningless and
    would pull FCM centroids in a random direction if embedded.
    """
    # Case a: PGP signed message wrapper
    # Strip the signed-message preamble ("Hash: SHA1" etc.) up to first blank line
    if _RE_PGP_SIGNED.search(text):
        # Remove the BEGIN PGP SIGNED MESSAGE line + headers up to blank line
        lines = text.splitlines()
        in_pgp_header = False
        cleaned_lines = []
        skip_until_blank = False
        for ln in lines:
            if _RE_PGP_SIGNED.match(ln.strip()):
                skip_until_blank = True
                continue
            if skip_until_blank:
                if ln.strip() == "":
                    skip_until_blank = False  # blank line = end of PGP header
                continue
            cleaned_lines.append(ln)
        text = "\n".join(cleaned_lines)

    # Case b: Truncate everything from -----BEGIN PGP onward
    # (covers BEGIN PGP SIGNATURE, BEGIN PGP MESSAGE, etc.)
    match = _RE_PGP_BEGIN.search(text)
    if match:
        text = text[: match.start()]

    return text


_RE_TRAILING_NON_ASCII = re.compile(r"[^\x00-\x7F]+$")


def _step10_strip_trailing_non_ascii(text: str) -> str:
    """
    Step 10 — Strip non-ASCII characters from the tail of the document.

    The latin-1 fallback decoder can leave artefacts like 'ÿ' at the end
    of some files. These are encoding noise, not semantic content.
    Applies only to the tail (right-strip) to avoid touching legitimate
    inline Unicode that may appear mid-text.
    """
    return _RE_TRAILING_NON_ASCII.sub("", text).rstrip()


def clean_text(raw_text: str) -> str | None:
    """
    Apply all 10 cleaning steps in order.
    Returns cleaned text, or None if the document should be dropped.
    """
    text = _step1_strip_header_block(raw_text)
    text = _step2_strip_residual_headers(text)
    text = _step3_strip_quotes(text)
    text = _step4_strip_signature(text)
    text = _step9_strip_pgp(text)                    # before URL/email subs
    text = _step5_replace_urls(text)
    text = _step6_replace_emails(text)
    text = _step7_normalise_whitespace(text)
    text = _step10_strip_trailing_non_ascii(text)    # after whitespace norm
    if not _step8_is_long_enough(text):
        return None
    return text


# ── Sub-phase 1d: Deduplication + JSON output ────────────────────────────────

def _sha256_key(text: str) -> str:
    """SHA-256 of first 300 chars — fast dedup key for cross-posted messages."""
    return hashlib.sha256(text[:300].encode("utf-8", errors="replace")).hexdigest()


def deduplicate_and_assign_ids(corpus: list[dict]) -> tuple[list[dict], dict]:
    """
    Remove duplicate documents and assign sequential IDs.

    A document is a duplicate if the SHA-256 of its first 300 cleaned chars
    matches one already seen (cross-posted messages are identical up to headers).

    Returns
    -------
    docs  : final clean document list [{id, text, category}]
    stats : dict with counts for logging
    """
    stats = {
        "raw":        len(corpus),
        "dropped_cleaning": 0,
        "dropped_dedup":    0,
        "final":      0,
    }

    seen: set[str] = set()
    docs: list[dict] = []

    for item in corpus:
        clean = item.get("clean_text")
        if clean is None:
            stats["dropped_cleaning"] += 1
            continue

        key = _sha256_key(clean)
        if key in seen:
            stats["dropped_dedup"] += 1
            continue
        seen.add(key)

        docs.append({"text": clean, "category": item["category"]})

    # Assign stable sequential IDs
    for idx, doc in enumerate(docs):
        doc["id"] = f"doc_{idx + 1:05d}"

    # Reorder keys: id, text, category
    docs = [{"id": d["id"], "text": d["text"], "category": d["category"]} for d in docs]

    stats["final"] = len(docs)
    return docs, stats


def save_clean_docs(docs: list[dict], data_dir: Path) -> None:
    """Write clean_docs.json to data_dir."""
    out = data_dir / "clean_docs.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    size_kb = out.stat().st_size / 1024
    log.info("Saved %s  (%d docs, %.0f KB)", out, len(docs), size_kb)


def log_stats(stats: dict) -> None:
    """Print a clean removal summary table."""
    total_removed = stats["dropped_cleaning"] + stats["dropped_dedup"]
    log.info("─" * 55)
    log.info("Final pipeline stats")
    log.info("  Raw documents            : %6d", stats["raw"])
    log.info("  Dropped (too short/empty): %6d", stats["dropped_cleaning"])
    log.info("  Dropped (duplicates)     : %6d", stats["dropped_dedup"])
    log.info("  ─" * 27)
    log.info("  Total removed            : %6d", total_removed)
    log.info("  Final clean corpus       : %6d", stats["final"])
    log.info("─" * 55)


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

    # 1b — load
    corpus = load_raw_corpus(raw_dir)

    # 1c — clean
    for item in corpus:
        item["clean_text"] = clean_text(item["raw_text"])

    # 1d — dedup, assign IDs, save
    docs, stats = deduplicate_and_assign_ids(corpus)
    log_stats(stats)
    save_clean_docs(docs, data_dir)

    # Sanity check
    if stats["final"] < 100:
        log.error(
            "Only %d docs produced. Check --raw_dir path.",
            stats["final"],
        )
        sys.exit(1)

    log.info("Phase 1 complete. ✓")


if __name__ == "__main__":
    main()
