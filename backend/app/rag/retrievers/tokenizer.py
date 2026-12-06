"""Vietnamese-aware tokenizers for BM25 and exact code/date preservation."""
from __future__ import annotations

import re
import unicodedata
from typing import List

from app.core.contracts import normalize_nfc

# Preserves exact course codes (SE114, CS114, SIM-101), ISO/VN dates (2026-12-20, 20/12/2026),
# decimal numbers (8.5), and Unicode Vietnamese word tokens.
_TOKEN_RE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r"|[A-Za-z]{2,6}-?\d{2,4}[A-Za-z0-9]*"
    r"|\d+(?:[.,]\d+)?"
    r"|[^\W_]+)",
    re.UNICODE,
)


def strip_vietnamese_accents(text: str) -> str:
    """Fold Vietnamese diacritics (including đ/Đ -> d/D) for secondary lexical alias channel."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def tokenize_vietnamese_canonical(text: str) -> List[str]:
    """NFC-normalized, lowercase tokenizer preserving Vietnamese diacritics, negation, codes, dates."""
    if not text:
        return []
    nfc = normalize_nfc(text).lower()
    return _TOKEN_RE.findall(nfc)


def tokenize_vietnamese_accent_folded(text: str) -> List[str]:
    """Accent-folded lexical tokens used ONLY as a secondary channel alongside canonical tokens."""
    if not text:
        return []
    folded = strip_vietnamese_accents(normalize_nfc(text)).lower()
    return _TOKEN_RE.findall(folded)


def tokenize_vietnamese_underthesea(text: str) -> List[str]:
    """Optional Vietnamese word-segmented tokenizer using installed `underthesea`."""
    if not text:
        return []
    nfc = normalize_nfc(text).strip()
    if not nfc:
        return []
    try:
        from underthesea import word_tokenize

        segmented = word_tokenize(nfc, format="text")
    except Exception:
        return tokenize_vietnamese_canonical(nfc)

    tokens: List[str] = []
    for raw in segmented.lower().split():
        # Preserve multi-syllable compounds like 'công_nghệ_phần_mềm' AND exact codes/dates
        cleaned = raw.strip(".,;:!?()[]{}\"'`“”‘’–—")
        if not cleaned:
            continue
        tokens.append(cleaned)
        if "_" in cleaned:
            for part in cleaned.split("_"):
                if part:
                    tokens.append(part)
    return tokens


def extract_exact_codes(text: str) -> List[str]:
    """Extract course/policy codes like SE114, CS114, SIM-101, SIM-PRG1, SIM-MT1A, K18, SIM26."""
    if not text:
        return []
    nfc = normalize_nfc(text)
    codes = re.findall(
        r"\b(?:[A-Za-z]{2,6}-[A-Za-z0-9]*\d[A-Za-z0-9]*|[A-Za-z]{2,6}\d{2,4}[A-Za-z0-9]*|K\d{2}|SIM\d{2})\b",
        nfc,
    )
    seen = set()
    out: List[str] = []
    for c in codes:
        up = c.upper()
        if up not in seen:
            seen.add(up)
            out.append(up)
    return out
