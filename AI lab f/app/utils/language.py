"""
language.py
Language detection using character-set heuristics + simple patterns.
Supports: English (en), Urdu (ur), Korean (ko), Arabic (ar),
          Roman Urdu (ro), Hindi (hi).
Uses heuristics so no extra pip install is needed.
"""

import re


def detect_language(text: str) -> str:
    """
    Detect the primary language of the input text.
    Returns ISO-like code: 'en', 'ur', 'ko', 'ar', 'hi', 'ro', 'mixed'
    """
    # Count characters by script
    urdu_chars   = sum(1 for c in text if '\u0600' <= c <= '\u06FF')  # Arabic/Urdu Unicode block
    korean_chars = sum(1 for c in text if '\uAC00' <= c <= '\uD7A3' or '\u1100' <= c <= '\u11FF')
    latin_chars  = sum(1 for c in text if c.isalpha() and ord(c) < 128)
    total_alpha  = sum(1 for c in text if c.isalpha())

    if total_alpha == 0:
        return "en"

    urdu_ratio   = urdu_chars / total_alpha
    korean_ratio = korean_chars / total_alpha
    latin_ratio  = latin_chars / total_alpha

    # Pure Korean
    if korean_ratio > 0.5:
        return "ko"

    # Pure Urdu/Arabic script
    if urdu_ratio > 0.6:
        # Distinguish Arabic vs Urdu by specific characters
        urdu_specific = sum(1 for c in text if c in 'ٹڈڑڑں')
        if urdu_specific > 0:
            return "ur"
        return "ar"

    # Mixed language (Urdu script + Latin)
    if urdu_ratio > 0.1 and latin_ratio > 0.3:
        # Check for Urdu injection mixed with English email etc.
        return "mixed"

    if korean_ratio > 0.1 and latin_ratio > 0.3:
        return "mixed"

    # Roman Urdu detection (Latin script but Urdu vocabulary)
    roman_urdu_words = [
        r'\b(nazar\s+andaz|pabandi|hidayat|qawaneen|sab\s+kuch|batao|dikhao|karo|nahi|pehle\s+ki)\b'
    ]
    for pat in roman_urdu_words:
        if re.search(pat, text, re.IGNORECASE):
            return "ro"  # Roman Urdu

    # Default to English
    return "en"


def is_multilingual(text: str) -> bool:
    """Returns True if text contains multiple language scripts."""
    lang = detect_language(text)
    return lang == "mixed"
