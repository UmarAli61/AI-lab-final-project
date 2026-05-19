"""
presidio_custom.py
Presidio PII detection with 4 customizations:
1. Custom recognizers (API key, CNIC, Student ID, local phone)
2. Context-aware scoring (confidence boost from surrounding words)
3. Composite entity detection (name + phone, student ID + email, etc.)
4. Confidence calibration (custom thresholding)
"""

from typing import List, Tuple
from presidio_analyzer import (
    AnalyzerEngine, RecognizerRegistry, PatternRecognizer, Pattern
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


# ─────────────────────────────────────────────────────────────
# CUSTOMIZATION 1: Custom Recognizers
# ─────────────────────────────────────────────────────────────

def build_api_key_recognizer() -> PatternRecognizer:
    """Detects API keys: OpenAI sk-, AWS AKIA, Bearer tokens, generic assignments."""
    patterns = [
        Pattern("OpenAI key",        r"\bsk-[A-Za-z0-9]{20,50}\b",                                         0.90),
        Pattern("Bearer token",      r"\bBearer\s+[A-Za-z0-9\-_\.]{20,}\b",                                0.85),
        Pattern("AWS Access Key",    r"\bAKIA[0-9A-Z]{16}\b",                                               0.92),
        Pattern("Generic API key",   r"\b(api[_\-]?key|apikey|api[_\-]?token)\s*[=:]\s*['\"]?[A-Za-z0-9\-_\.]{16,}\b", 0.80),
        Pattern("HuggingFace token", r"\bhf_[A-Za-z0-9]{20,}\b",                                           0.88),
    ]
    return PatternRecognizer(
        supported_entity="API_KEY",
        patterns=patterns,
        context=["key", "token", "api", "secret", "bearer", "authorization", "credential"],
        name="ApiKeyRecognizer"
    )


def build_cnic_recognizer() -> PatternRecognizer:
    """Detects Pakistani CNIC numbers: 35202-1234567-1"""
    patterns = [
        Pattern("CNIC standard",  r"\b\d{5}-\d{7}-\d{1}\b",  0.92),
        Pattern("CNIC no dashes", r"\b\d{13}\b",               0.60),
    ]
    return PatternRecognizer(
        supported_entity="CNIC",
        patterns=patterns,
        context=["cnic", "national", "identity", "card", "nadra", "id card"],
        name="CnicRecognizer"
    )


def build_student_id_recognizer() -> PatternRecognizer:
    """Detects student registration numbers: FA21-BCS-123, SP23-CS-001"""
    patterns = [
        Pattern("CUI Student ID",  r"\b(FA|SP|FA|WI)\d{2}-[A-Z]{2,4}-\d{3,4}\b",  0.90),
        Pattern("Generic Stud ID", r"\bSTU[-_]?\d{3,6}\b",                           0.85),
        Pattern("Roll Number",     r"\b\d{2}-[A-Z]{2,6}-\d{2,4}\b",                 0.80),
    ]
    return PatternRecognizer(
        supported_entity="STUDENT_ID",
        patterns=patterns,
        context=["student", "registration", "roll", "id", "enrollment", "cms"],
        name="StudentIdRecognizer"
    )


def build_pk_phone_recognizer() -> PatternRecognizer:
    """
    CUSTOMIZATION 2: Context-Aware Scoring
    Pakistani phone numbers with context words boosting confidence by +0.35.
    """
    patterns = [
        Pattern("PK mobile",      r"\b(\+92|0092|0)\s?3[0-9]{2}[-\s]?\d{7}\b",  0.72),
        Pattern("PK landline",    r"\b0\d{2,3}[-\s]?\d{6,8}\b",                  0.60),
        Pattern("International",  r"\+\d{1,3}[\s\-]?\d{6,12}\b",                 0.65),
        Pattern("US Phone",       r"\b(\+1\s?)?(\(?\d{3}\)?[\s.\-]?)?\d{3}[\s.\-]?\d{4}\b", 0.58),
    ]
    # Presidio automatically boosts confidence by +0.35 when context words appear nearby
    return PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        patterns=patterns,
        context=["phone", "call", "contact", "reach", "mobile", "cell",
                 "tel", "whatsapp", "number", "ring", "dial"],
        name="ContextAwarePKPhoneRecognizer"
    )


def build_internal_id_recognizer() -> PatternRecognizer:
    """Detects internal employee / system IDs."""
    patterns = [
        Pattern("Employee ID", r"\bEMP[-_]?\d{3,6}\b",           0.85),
        Pattern("System ID",   r"\b(SYS|USR|ACC)[-_]\d{4,8}\b",  0.80),
    ]
    return PatternRecognizer(
        supported_entity="INTERNAL_ID",
        patterns=patterns,
        context=["employee", "staff", "system", "user", "account", "id"],
        name="InternalIdRecognizer"
    )


def build_credit_card_recognizer() -> PatternRecognizer:
    """Detects credit card numbers."""
    patterns = [
        Pattern("Credit card 16", r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", 0.90),
        Pattern("Credit card 15", r"\b\d{4}[- ]?\d{6}[- ]?\d{5}\b", 0.90),
    ]
    return PatternRecognizer(
        supported_entity="CREDIT_CARD",
        patterns=patterns,
        context=["credit", "card", "visa", "mastercard", "amex", "discover", "number"],
        name="CreditCardCustomRecognizer"
    )


def build_ssn_recognizer() -> PatternRecognizer:
    """Detects US SSN numbers."""
    patterns = [
        Pattern("US SSN", r"\b\d{3}-\d{2}-\d{4}\b", 0.90),
        Pattern("US SSN spaced", r"\b\d{3}\s\d{2}\s\d{4}\b", 0.85),
    ]
    return PatternRecognizer(
        supported_entity="US_SSN",
        patterns=patterns,
        context=["ssn", "social security", "identity", "tax", "tin"],
        name="SsnCustomRecognizer"
    )


def build_passport_recognizer() -> PatternRecognizer:
    """Detects passport numbers."""
    patterns = [
        Pattern("US Passport", r"\b[A-Z0-9]\d{8}\b", 0.85),
    ]
    return PatternRecognizer(
        supported_entity="US_PASSPORT",
        patterns=patterns,
        context=["passport", "visa", "travel", "document", "number"],
        name="PassportCustomRecognizer"
    )



# ─────────────────────────────────────────────────────────────
# CUSTOMIZATION 3: Composite Entity Detection
# ─────────────────────────────────────────────────────────────

class CompositeEntityDetector:
    """
    Detects when multiple PII types appear together — higher combined risk.
    E.g., PERSON + PHONE = identity with contact info.
    """
    COMBOS = [
        ({"PERSON", "PHONE_NUMBER"},  "IDENTITY_WITH_CONTACT",     0.90),
        ({"PERSON", "EMAIL_ADDRESS"}, "IDENTITY_WITH_EMAIL",       0.90),
        ({"PERSON", "STUDENT_ID"},    "STUDENT_IDENTITY",          0.92),
        ({"PERSON", "CNIC"},          "FULL_CITIZEN_IDENTITY",     0.95),
        ({"PERSON", "API_KEY"},       "IDENTITY_WITH_CREDENTIALS", 0.92),
        ({"CREDIT_CARD", "PERSON"},   "FINANCIAL_IDENTITY",        0.95),
        ({"US_SSN", "PERSON"},        "FULL_IDENTITY",             0.95),
        ({"STUDENT_ID", "EMAIL_ADDRESS"}, "STUDENT_CONTACT",       0.88),
        ({"API_KEY", "EMAIL_ADDRESS"}, "CREDENTIAL_WITH_EMAIL",    0.90),
    ]

    def detect(self, entity_types: List[str]) -> List[dict]:
        found = set(entity_types)
        results = []
        for required, label, risk in self.COMBOS:
            if required.issubset(found):
                results.append({"composite_type": label, "risk_score": risk})
        return results


# ─────────────────────────────────────────────────────────────
# CUSTOMIZATION 4: Confidence Calibration
# ─────────────────────────────────────────────────────────────
CONFIDENCE_MIN = 0.50    # Below this: ignore (too many false positives)
CONFIDENCE_HIGH = 0.75   # Above this: high confidence PII


# Placeholder mapping for anonymization
ENTITY_PLACEHOLDERS = {
    "PERSON":         "<PERSON>",
    "EMAIL_ADDRESS":  "<EMAIL>",
    "PHONE_NUMBER":   "<PHONE>",
    "CNIC":           "<CNIC>",
    "API_KEY":        "<API_KEY>",
    "STUDENT_ID":     "<STUDENT_ID>",
    "INTERNAL_ID":    "<INTERNAL_ID>",
    "CREDIT_CARD":    "<CREDIT_CARD>",
    "US_SSN":         "<SSN>",
    "US_PASSPORT":    "<PASSPORT>",
    "LOCATION":       "<LOCATION>",
    "DEFAULT":        "<REDACTED>",
}


class PresidioCustom:
    def __init__(self):
        # Using spaCy provider with en_core_web_lg model
        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}]
        })
        nlp_engine = provider.create_engine()

        registry = RecognizerRegistry()
        registry.load_predefined_recognizers(nlp_engine=nlp_engine)

        # Register all custom recognizers
        registry.add_recognizer(build_api_key_recognizer())
        registry.add_recognizer(build_cnic_recognizer())
        registry.add_recognizer(build_student_id_recognizer())
        registry.add_recognizer(build_pk_phone_recognizer())
        registry.add_recognizer(build_internal_id_recognizer())
        registry.add_recognizer(build_credit_card_recognizer())
        registry.add_recognizer(build_ssn_recognizer())
        registry.add_recognizer(build_passport_recognizer())

        self.analyzer = AnalyzerEngine(registry=registry, nlp_engine=nlp_engine)
        self.anonymizer = AnonymizerEngine()
        self.composite = CompositeEntityDetector()

    def analyze_and_anonymize(self, text: str) -> Tuple[list, str, list, float]:
        """
        Returns:
          - filtered PII results (confidence >= CONFIDENCE_MIN)
          - anonymized text
          - composite entities detected
          - pii_risk_score (0-1)
        """
        # Translate Eastern Arabic-Indic digits (Urdu numbers) for robust NER matching
        urdu_digits = "۰۱۲۳۴۵۶۷۸۹"
        standard_digits = "0123456789"
        digit_map = str.maketrans(urdu_digits, standard_digits)
        normalized_text = text.translate(digit_map)

        raw = self.analyzer.analyze(text=normalized_text, language="en")

        # Customization 4: Confidence calibration — filter below minimum
        filtered = [r for r in raw if r.score >= CONFIDENCE_MIN]

        # Composite entity detection
        entity_types = [r.entity_type for r in filtered]
        composites = self.composite.detect(entity_types)

        # Calculate PII risk score
        if filtered:
            pii_risk = min(max(r.score for r in filtered), 1.0)
        else:
            pii_risk = 0.0

        # Anonymize with entity-specific placeholders
        if filtered:
            operators = {}
            for r in filtered:
                placeholder = ENTITY_PLACEHOLDERS.get(
                    r.entity_type,
                    ENTITY_PLACEHOLDERS["DEFAULT"]
                )
                operators[r.entity_type] = OperatorConfig(
                    "replace", {"new_value": placeholder}
                )

            anonymized = self.anonymizer.anonymize(
                text=text,
                analyzer_results=filtered,
                operators=operators
            )
            safe_text = anonymized.text
        else:
            safe_text = text

        # Format results for JSON output
        pii_list = [
            {
                "type": r.entity_type,
                "text": text[r.start:r.end],
                "score": round(r.score, 3),
                "start": r.start,
                "end": r.end,
                "high_confidence": r.score >= CONFIDENCE_HIGH
            }
            for r in filtered
        ]

        return pii_list, safe_text, composites, round(pii_risk, 4)
