"""Input validation and normalization (replaces fragile error-string heuristics from F15)."""
from __future__ import annotations

import re

from fastapi import HTTPException

from app.config import settings
from app.core.contracts import normalize_nfc


def clean_and_validate_input(text: str) -> str:
    """Normalize NFC, strip HTML tags, preserve punctuation/negation/codes, enforce length bound."""
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

    clean_text = normalize_nfc(text)
    clean_text = re.sub(r"<[^>]+>", "", clean_text)
    clean_text = " ".join(clean_text.split())

    if not clean_text:
        raise HTTPException(status_code=400, detail="Câu hỏi không hợp lệ sau khi chuẩn hoá.")

    if len(clean_text) > settings.MAX_INPUT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Câu hỏi quá dài. Vui lòng tóm tắt dưới {settings.MAX_INPUT_LENGTH} ký tự.",
        )

    return clean_text


def is_error_response(answer: str, status: str | None = None) -> bool:
    """Typed status check first; fallback ONLY checks empty answer (fixes F15 false positives)."""
    if status is not None:
        return status in {"error", "unavailable", "cancelled"}
    return not answer or not answer.strip()
