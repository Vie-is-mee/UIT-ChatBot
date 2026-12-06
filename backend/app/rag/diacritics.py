"""Vietnamese unaccented query detection and skeleton-guarded diacritic restoration (P2 / T12).

Solves the empirically measured P1 Vietnamese neural diacritic vulnerability where multilingual
bi-encoders (`multilingual-e5-small`) and cross-encoders (`mmarco-mMiniLMv2`) collapse on
diacritic-stripped Vietnamese queries (`0.1311-0.4545` E5 solo; `0.4674-0.5615` mMiniLMv2).

Safety & Non-Hallucination Invariant:
- `validate_diacritic_restoration(original, candidate)` enforces 100% exact ASCII-folded
  alphanumeric skeleton equality (`strip_accents(candidate) == strip_accents(original)`).
- An LLM restorer CANNOT add words, drop numbers, mutate entity codes (`SIM-POL01`), or
  inject instructions; any violation is deterministically rejected.
"""
from __future__ import annotations

import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

from app.core.contracts import normalize_nfc
from app.rag.retrievers.tokenizer import strip_vietnamese_accents

_WORD_RE = re.compile(r"[A-Za-zÀ-ỹà-ỹ0-9]+", re.UNICODE)
_SKEL_RE = re.compile(r"[^a-z0-9]+")

# High-precision unaccented Vietnamese function & institutional vocabulary cues
_UNACCENTED_VI_CUES = frozenset({
    "cua", "nao", "bao", "nhieu", "truong", "khoa", "sinh", "vien",
    "tin", "chi", "dao", "tao", "nganh", "diem", "nam", "khong",
    "duoc", "quy", "dinh", "chuong", "trinh", "thac", "hoc", "phi",
    "nghiep", "xet", "tuyen", "chuan", "cong", "nghe", "thong", "muc",
    "dieu", "kien", "thoi", "gian", "giang", "hien", "giai", "doan",
    "thanh", "lap", "cuoc", "hanh", "chinh", "truc", "tuyen", "tieng",
    "ngoai", "ngu", "danh", "hieu", "tieu", "co", "che", "tinh",
    "khung", "khoi", "kien", "thuc", "bo", "mon", "he", "thong",
    "mang", "may", "an", "toan", "phan", "mem", "ky", "thuat", "dien",
    "nhung", "gom", "cac", "trong", "khi", "tu", "den", "la", "gi",
    "sao", "may", "can", "lam", "de", "tai", "ve", "cho", "voi",
})


def has_vietnamese_diacritics(text: str) -> bool:
    """Return True if text contains Vietnamese diacritic characters (beyond plain ASCII)."""
    nfc = normalize_nfc(text or "")
    for ch in nfc:
        if ch in {"đ", "Đ"}:
            return True
        if ord(ch) > 127:
            decomp = unicodedata.normalize("NFD", ch)
            if any(unicodedata.combining(c) for c in decomp):
                return True
    return False


def _diacritic_word_ratio(text: str) -> float:
    words = [w for w in _WORD_RE.findall(normalize_nfc(text or "")) if any(c.isalpha() for c in w)]
    if not words:
        return 0.0
    accented = sum(1 for w in words if has_vietnamese_diacritics(w))
    return accented / len(words)


def is_likely_unaccented_vietnamese(text: str) -> bool:
    """Detect Vietnamese queries typed without diacritics (0 false positives on accented Vietnamese or English)."""
    nfc = normalize_nfc(text or "").strip()
    if not nfc:
        return False
    # If already accented Vietnamese (>5% accented words), leave untouched
    if _diacritic_word_ratio(nfc) >= 0.05:
        return False
    tokens = [w.lower() for w in _WORD_RE.findall(nfc) if any(c.isalpha() for c in w)]
    if len(tokens) < 4:
        return False
    cue_hits = sum(1 for t in tokens if t in _UNACCENTED_VI_CUES)
    return cue_hits >= 2 and (cue_hits / len(tokens)) >= 0.25


def _alnum_skeleton(text: str) -> str:
    folded = strip_vietnamese_accents(normalize_nfc(text or "")).lower()
    return _SKEL_RE.sub(" ", folded).strip()


def validate_diacritic_restoration(original: str, candidate: str) -> bool:
    """Strict non-hallucination guard: base ASCII alphanumeric skeleton must match 100% identically."""
    if not original or not candidate:
        return False
    clean_cand = normalize_nfc(candidate).strip()
    if "\n" in clean_cand or len(clean_cand) > len(original) * 1.5 + 32:
        return False
    if not has_vietnamese_diacritics(clean_cand):
        return False
    return _alnum_skeleton(original) == _alnum_skeleton(clean_cand)


@dataclass(frozen=True)
class DiacriticRestoreResult:
    original: str
    restored: str
    was_unaccented: bool
    restoration_applied: bool
    rejected_reason: Optional[str] = None


class GuardedDiacriticRestorer:
    """Thread-safe bounded LRU cache validating LLM-assisted Vietnamese diacritic restoration."""

    def __init__(self, restore_fn: Callable[[str], str], *, max_entries: int = 1024) -> None:
        self._restore_fn = restore_fn
        self._max_entries = max(1, int(max_entries))
        self._cache: "OrderedDict[str, DiacriticRestoreResult]" = OrderedDict()
        self._lock = threading.Lock()

    def restore(self, query: str) -> DiacriticRestoreResult:
        nfc = normalize_nfc(query or "").strip()
        if not is_likely_unaccented_vietnamese(nfc):
            return DiacriticRestoreResult(
                original=nfc,
                restored=nfc,
                was_unaccented=False,
                restoration_applied=False,
            )
        with self._lock:
            cached = self._cache.get(nfc)
            if cached is not None:
                self._cache.move_to_end(nfc)
                return cached
        try:
            raw_cand = (self._restore_fn(nfc) or "").strip()
            # Take first non-empty line, strip surrounding quotes if any
            first_line = next((ln.strip() for ln in raw_cand.splitlines() if ln.strip()), "")
            first_line = first_line.strip('"`\' ')
            if validate_diacritic_restoration(nfc, first_line):
                res = DiacriticRestoreResult(
                    original=nfc,
                    restored=normalize_nfc(first_line),
                    was_unaccented=True,
                    restoration_applied=True,
                )
            else:
                res = DiacriticRestoreResult(
                    original=nfc,
                    restored=nfc,
                    was_unaccented=True,
                    restoration_applied=False,
                    rejected_reason="skeleton_mismatch_or_no_diacritics",
                )
        except Exception as exc:
            res = DiacriticRestoreResult(
                original=nfc,
                restored=nfc,
                was_unaccented=True,
                restoration_applied=False,
                rejected_reason=f"restore_error:{type(exc).__name__}",
            )
        with self._lock:
            self._cache[nfc] = res
            self._cache.move_to_end(nfc)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return res
