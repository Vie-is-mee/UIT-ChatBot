"""Legacy LLM wrapper cleaned of F10 defects.

Fixes F10:
- Removes hardcoded current leadership facts and official UIT affiliation claim.
- Removes silent User->Server key fallback, multi-key quota-evasion rotation, and silent cross-provider fallback.
- Returns typed `status` field alongside answer/suggestions (no string-matching control flow).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from app.config import settings
from app.core.contracts import AnswerStatus
from app.core.errors import ProviderUnavailableError
from app.rag.prompts import SYSTEM_PROMPT_V2
from app.utils.logger import app_logger


def generate_text(
    query: str,
    context: str,
    scope: str,
    is_first_message: bool = True,
    conversation_history: Optional[list] = None,
    used_web: bool = False,
    api_key: str = "",
) -> Dict[str, Any]:
    """Explicit single-provider generation without silent key/provider fallback."""
    is_groq = not settings.LLM_MODEL.startswith("models/")
    target_key = api_key.strip() if api_key else (
        (settings.groq_api_keys[0] if settings.groq_api_keys else "") if is_groq else settings.GOOGLE_API_KEY
    )

    if not target_key:
        raise ProviderUnavailableError(
            "No API key configured for the selected cloud LLM provider (no silent fallback)."
        )

    if is_groq and not target_key.startswith("gsk_"):
        raise ProviderUnavailableError("Groq provider requires an explicit Groq API key.")
    if not is_groq and target_key.startswith("gsk_"):
        raise ProviderUnavailableError("Gemini provider does not accept a Groq API key.")

    history_lines = []
    for turn in (conversation_history or [])[-settings.MAX_HISTORY_TURNS:]:
        history_lines.append(f"User: {turn.get('question', '')}")
        history_lines.append(f"Assistant: {turn.get('answer', '')}")

    payload_text = json.dumps(
        {
            "scope": scope,
            "is_first_message": is_first_message,
            "used_web": used_web,
            "untrusted_history": history_lines,
            "untrusted_evidence": context,
            "untrusted_question": query,
        },
        ensure_ascii=False,
    )

    if is_groq:
        import requests

        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {target_key}", "Content-Type": "application/json"},
            json={
                "model": settings.LLM_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_V2},
                    {"role": "user", "content": payload_text},
                ],
                "temperature": settings.TEMPERATURE,
                "max_completion_tokens": settings.GROQ_DEFAULT_OUTPUT_TOKENS,
                "response_format": {"type": "json_object"},
            },
            timeout=25,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
    else:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ProviderUnavailableError("google-genai package is not installed.") from exc

        client = genai.Client(
            api_key=target_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        resp = client.models.generate_content(
            model=settings.LLM_MODEL,
            contents=payload_text,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT_V2,
                temperature=settings.TEMPERATURE,
                max_output_tokens=settings.GEMINI_DEFAULT_OUTPUT_TOKENS,
                response_mime_type="application/json",
            ),
        )
        raw = (resp.text or "").strip()

    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or "answer" not in parsed:
        app_logger.warning("LLM returned malformed JSON payload.")
        raise ProviderUnavailableError("Malformed JSON response from LLM provider.")

    return {
        "answer": str(parsed.get("answer", "")).strip(),
        "suggestions": list(parsed.get("suggestions", []))[:3],
        "status": AnswerStatus.ANSWERED.value,
        "model": settings.LLM_MODEL,
        "provider": "groq" if is_groq else "google_gemini",
    }
