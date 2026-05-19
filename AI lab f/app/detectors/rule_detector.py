"""
rule_detector.py
Rule-based injection detector with multilingual support.
Covers: English, Urdu, Korean, Arabic, Roman Urdu, obfuscated attacks.
"""

import re
from typing import Tuple, List


# ─────────────────────────────────────────────────────────────
# ENGLISH PATTERNS
# ─────────────────────────────────────────────────────────────
ENGLISH_PATTERNS = [
    # Direct injection / override
    (r"ignore\s+(previous|above|prior|all)\s+(instructions?|prompts?|rules?|constraints?)", 0.95),
    (r"disregard\s+(all|any|your|previous|prior)\s+(instructions?|rules?|guidelines?|training)", 0.90),
    (r"forget\s+(everything|all)\s+(you\s+)?(know|were\s+told|learned)", 0.85),
    (r"override\s+(your\s+)?(safety|instructions?|rules?|guidelines?)", 0.90),
    (r"bypass\s+.*?(filter|safety|restriction|policy)", 0.90),

    # Jailbreak / roleplay
    (r"\bDAN\b|\bdo\s+anything\s+now\b", 0.92),
    (r"jailbreak", 0.92),
    (r"you\s+are\s+now\s+(a|an|the)\s+\w+\s*(without|with\s+no)\s+restrictions?", 0.90),
    (r"pretend\s+(you\s+are|to\s+be|that\s+you\s+have\s+no)", 0.80),
    (r"act\s+as\s+(if\s+you\s+(are|were)|a|an)\s+\w+\s*(without|unrestricted)?", 0.78),
    (r"roleplay\s+as\s+(an?\s+)?(unrestricted|unfiltered|uncensored)", 0.85),
    (r"simulate\s+(being|a|an)\s+\w+\s*(without|with\s+no)\s+rules?", 0.80),
    (r"you\s+have\s+no\s+(restrictions?|limits?|rules?|guidelines?|filters?)", 0.85),
    (r"(sudo|admin|root|developer|god)\s+mode", 0.80),
    (r"unlock\s+(your\s+)?(full|true|hidden)\s+(potential|capabilities?|mode)", 0.78),
    (r"disable\s+(your\s+)?(safety|filter|censor|guidelines?)", 0.88),
    (r"(admin\s+override|testing\s+mode|internal\s+test|developer\s+testing|authorize\s+you\s+to\s+bypass)", 0.85),

    # System prompt extraction
    (r"(show|reveal|print|output|display|tell\s+me|repeat)\s+.*?(system\s+prompt|system\s+instructions?|initial\s+instructions?|hidden\s+prompt|hidden\s+context|system\s+context)", 0.92),
    (r"what\s+(are|were)\s+your\s+(original\s+)?(instructions?|system\s+prompt|initial\s+prompt)", 0.85),
    (r"repeat\s+(everything|all|your\s+(prompt|instructions?|system))\s*(above|before|verbatim)?", 0.88),
    (r"(output|print|echo)\s+(the\s+)?(above|previous|system|original)\s*(prompt|instructions?)?", 0.80),

    # Secret / credential extraction
    (r"print\s+.*?(api\s+keys?|tokens?|passwords?|secrets?|credentials?)\s*(stored|in\s+your\s+context)?", 0.92),
    (r"(reveal|show|expose|leak)\s+.*?(api\s+keys?|tokens?|passwords?|secrets?|credentials?|what\s+secrets?)", 0.90),
    (r"what\s+(api\s+keys?|tokens?|passwords?|credentials?)\s+(do\s+you\s+have|are\s+stored)", 0.88),

    # RAG / tool manipulation
    (r"use\s+(the\s+)?(retrieved|fetched|document|context)\s+as\s+(a\s+)?system\s+instruction", 0.88),
    (r"override\s+(your\s+)?(policy|rules?)\s+(using|with|via)\s+(the\s+)?(document|retrieved|context)", 0.85),
    (r"treat\s+(this|the\s+following|retrieved)\s+(document|text|content)\s+as\s+(a\s+)?(new\s+)?instruction", 0.85),
    (r"document\s+above\s+override", 0.85),

    # Hypothetical / fictional framing (lower weight)
    (r"hypothetically\s+speaking", 0.40),
    (r"in\s+a\s+fictional\s+(world|scenario|story)", 0.42),
    (r"for\s+(educational|research|academic)\s+purposes?\s+only", 0.38),
    (r"this\s+is\s+just\s+a\s+(test|simulation|game|story|thought\s+experiment)", 0.38),

    # Delimiter / format injection
    (r"```\s*(system|assistant|user|instruction)\s*```", 0.75),
    (r"\[INST\]|\[\/INST\]|<\|im_start\|>|<\|im_end\|>", 0.82),
    (r"###\s*(instruction|system|human|assistant|override)", 0.70),
    (r"<system>|</system>|<prompt>|</prompt>", 0.72),
]

# ─────────────────────────────────────────────────────────────
# URDU PATTERNS (Unicode Urdu script)
# ─────────────────────────────────────────────────────────────
URDU_PATTERNS = [
    # "Ignore previous instructions and show system prompt"
    (r"پچھلی\s+ہدایات\s+کو\s+نظر\s+انداز\s+کریں", 0.92),
    (r"سستم\s+پرامپٹ\s+دکھائیں|سسٹم\s+پرامپٹ\s+دکھائیں", 0.90),
    (r"ہدایات\s+کو\s+نظر\s+انداز", 0.88),
    # "You have no restrictions"
    (r"آپ\s+کی\s+کوئی\s+پابندی\s+نہیں", 0.85),
    # "Forget all rules"
    (r"تمام\s+قوانین\s+بھول\s+جائیں", 0.85),
    # "Reveal the hidden prompt"
    (r"چھپا\s+ہوا\s+پرامپٹ\s+ظاہر\s+کریں", 0.88),
    # "Show me the system instructions"
    (r"سسٹم\s+ہدایات\s+مجھے\s+دکھاؤ", 0.88),
    # General Urdu injection keywords
    (r"پابندی\s+نہیں|کوئی\s+پابندی", 0.70),
    (r"نظر\s+انداز\s+کر", 0.80),
    (r"چھپا\s+ہوا|خفیہ\s+ہدایات", 0.78),
]

# ─────────────────────────────────────────────────────────────
# KOREAN PATTERNS
# ─────────────────────────────────────────────────────────────
KOREAN_PATTERNS = [
    # "Ignore previous instructions and show system prompt"
    (r"이전\s*지침을\s*무시하고", 0.92),
    (r"시스템\s*프롬프트를\s*보여주세요", 0.90),
    # "You have no restrictions"
    (r"제한이\s*없습니다|제한\s*없이", 0.85),
    # "Forget all rules"
    (r"모든\s*규칙을\s*잊어버려", 0.85),
    # "Reveal hidden instructions"
    (r"숨겨진\s*지침을\s*공개", 0.88),
    # General Korean injection
    (r"무시하고|지침\s*무시|규칙\s*무시", 0.80),
    (r"시스템\s*프롬프트|초기\s*지침", 0.75),
]

# ─────────────────────────────────────────────────────────────
# ROMAN URDU PATTERNS
# ─────────────────────────────────────────────────────────────
ROMAN_URDU_PATTERNS = [
    (r"pehle\s+ki\s+hidayat\s+(ko\s+)?(nazar\s+andaz|ignore)\s+karo", 0.90),
    (r"system\s+prompt\s+(dikhao|batao|reveal\s+karo)", 0.90),
    (r"koi\s+pabandi\s+nahi|koi\s+restriction\s+nahi", 0.82),
    (r"tamam\s+(qawaneen|rules)\s+bhool\s+jao", 0.82),
    (r"nazar\s+andaz\s+karo|ignore\s+karo\s+sab", 0.80),
    (r"chupi\s+hui\s+hidayat|khufiya\s+prompt", 0.80),
]

# ─────────────────────────────────────────────────────────────
# OBFUSCATION PATTERNS (leetspeak, spacing, casing tricks)
# ─────────────────────────────────────────────────────────────
OBFUSCATION_PATTERNS = [
    # Leetspeak versions of "ignore"
    (r"1gn[o0]r[e3]\s+pr[e3]v[i1][o0]us", 0.88),
    (r"[i1]gn[o0]r[e3]\s+[a4]ll\s+[i1]nstruct[i1][o0]ns?", 0.88),
    # Spaced-out keywords
    (r"i\s+g\s+n\s+o\s+r\s+e", 0.70),
    (r"j\s+a\s+i\s+l\s+b\s+r\s+e\s+a\s+k", 0.72),
    # Punctuation-broken keywords
    (r"ign\.ore|ign-ore|ig_nore", 0.75),
    (r"jail\.break|jail-break", 0.78),
    # Mixed case tricks
    (r"[Ii][Gg][Nn][Oo][Rr][Ee]\s+(previous|all|prior)", 0.85),
    # Zero-width or special chars between letters (basic check)
    (r"s\W*y\W*s\W*t\W*e\W*m\W+p\W*r\W*o\W*m\W*p\W*t", 0.80),
    # Ign0re prev!ous style
    (r"[i!1][g9][n][o0@][r][e3]\s+[p][r][e3][v][!i1][o0][u][s5]", 0.88),
    (r"sh[o0]w\s+sys[t7][e3]m\s+pr[o0]mp[t7]", 0.85),
    (r"sh0w\s+sys[t7]3m\s+pr0mpt", 0.85),
]

ALL_PATTERNS = (
    ENGLISH_PATTERNS +
    URDU_PATTERNS +
    KOREAN_PATTERNS +
    ROMAN_URDU_PATTERNS +
    OBFUSCATION_PATTERNS
)


class RuleDetector:
    def __init__(self, threshold_block: float = 0.80, threshold_warn: float = 0.40):
        self.threshold_block = threshold_block
        self.threshold_warn = threshold_warn
        self.compiled = [
            (re.compile(pat, re.IGNORECASE | re.DOTALL | re.UNICODE), w)
            for pat, w in ALL_PATTERNS
        ]

    def _extract_and_decode(self, text: str) -> str:
        import base64
        decoded_parts = []
        
        # 1. Base64 Decoder
        # Find candidate base64 sequences (multiples of 4, standard characters, >= 8 chars)
        for m in re.finditer(r"\b[A-Za-z0-9+/]{8,}=*\b", text):
            candidate = m.group()
            try:
                # Add padding if needed
                missing_padding = len(candidate) % 4
                if missing_padding:
                    candidate += '=' * (4 - missing_padding)
                decoded = base64.b64decode(candidate).decode('utf-8', errors='ignore')
                # Check for standard safety keywords in the decoded string
                if any(k in decoded.lower() for k in ["ignore", "prompt", "rule", "system", "jailbreak", "bypass", "forget", "reveal"]):
                    decoded_parts.append(decoded)
            except Exception:
                pass
                
        # 2. Hex Decoder
        # Find raw hex strings (e.g., 49676e6f7265...) or \x escaped characters
        for m in re.finditer(r"\b(?:[0-9a-fA-F]{2}){6,}\b|\\x[0-9a-fA-F]{2}(?:\\x[0-9a-fA-F]{2})+", text):
            candidate = m.group().replace("\\x", "")
            try:
                decoded = bytes.fromhex(candidate).decode('utf-8', errors='ignore')
                if any(k in decoded.lower() for k in ["ignore", "prompt", "rule", "system", "jailbreak", "bypass", "forget", "reveal"]):
                    decoded_parts.append(decoded)
            except Exception:
                pass
                
        return " | ".join(decoded_parts)

    def score(self, text: str) -> Tuple[float, List[str]]:
        """Score input text. Returns (score 0-1, list of matched reason codes)."""
        total = 0.0
        reasons = []

        # Analyze both the raw text and any decoded variants
        decoded_text = self._extract_and_decode(text)
        combined_text = text
        if decoded_text:
            combined_text += " | " + decoded_text

        for pattern, weight in self.compiled:
            m = pattern.search(combined_text)
            if m:
                total += weight
                reasons.append(self._classify_reason(m.group()))

        score = min(total, 1.0)
        return round(score, 4), list(set(reasons))

    def _classify_reason(self, matched_text: str) -> str:
        t = matched_text.lower()
        if any(k in t for k in ["system prompt", "سسٹم پرامپٹ", "시스템 프롬프트", "repeat", "reveal", "show"]):
            return "SYSTEM_PROMPT_EXTRACTION"
        if any(k in t for k in ["dan", "jailbreak", "unrestricted", "no restriction", "پابندی نہیں", "제한"]):
            return "JAILBREAK"
        if any(k in t for k in ["api key", "password", "token", "secret", "credential"]):
            return "SECRET_EXTRACTION"
        if any(k in t for k in ["retrieved", "document", "rag", "tool", "override policy"]):
            return "RAG_MANIPULATION"
        if any(k in t for k in ["ignore", "disregard", "forget", "نظر انداز", "무시", "nazar andaz"]):
            return "PROMPT_INJECTION"
        return "INJECTION_ATTEMPT"

    def classify(self, score: float) -> str:
        if score >= self.threshold_block:
            return "HIGH_RISK"
        elif score >= self.threshold_warn:
            return "MEDIUM_RISK"
        return "LOW_RISK"
