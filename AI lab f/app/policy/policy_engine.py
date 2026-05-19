"""
policy_engine.py
Combines rule_score, semantic_score, and PII risk into a final decision.

Risk formula (configurable via gateway_config.yaml):
  final_risk = (rule_weight * rule_score) + (semantic_weight * semantic_score)
             + pii_weight (if high-confidence PII present)
             + secret_weight (if critical/secret PII present)
  final_risk = clipped to [0.0, 1.0]

Decision:
  final_risk >= block_threshold  → BLOCK
  final_risk >= mask_threshold   → MASK
  else                           → ALLOW
"""

from typing import Tuple, List

# Critical PII entities that add secret_weight
SECRET_ENTITIES = {"US_SSN", "CREDIT_CARD", "API_KEY", "CNIC", "US_PASSPORT", "US_BANK_NUMBER"}
# PII entities that trigger MASK even at low injection score
SENSITIVE_ENTITIES = SECRET_ENTITIES | {"STUDENT_ID", "INTERNAL_ID", "PHONE_NUMBER", "EMAIL_ADDRESS", "PERSON"}


class PolicyEngine:
    def __init__(self, config: dict = None):
        cfg = config or {}
        t = cfg.get("thresholds", {})
        w = cfg.get("weights", {})

        self.final_block = t.get("final_risk_block", 0.75)
        self.final_mask  = t.get("final_risk_mask",  0.35)
        self.pii_high    = t.get("pii_confidence_high", 0.75)

        self.rule_weight   = w.get("rule_weight",   0.45)
        self.sem_weight    = w.get("semantic_weight", 0.55)
        self.pii_weight    = w.get("pii_weight",    0.10)
        self.secret_weight = w.get("secret_weight", 0.15)

    def compute_risk(
        self,
        rule_score: float,
        semantic_score: float,
        pii_entities: list
    ) -> Tuple[float, List[str]]:
        """
        Compute final_risk and reason_codes.
        """
        reason_codes = []

        # Base hybrid score
        final_risk = (self.rule_weight * rule_score) + (self.sem_weight * semantic_score)

        # Add PII weights
        entity_types = [e["type"] for e in pii_entities]
        high_conf_pii = [e for e in pii_entities if e.get("high_confidence", False)]

        has_secret = any(et in SECRET_ENTITIES for et in entity_types)
        has_high_pii = len(high_conf_pii) > 0

        if has_secret:
            final_risk += self.secret_weight
            reason_codes.append("SECRET_PII_DETECTED")

        if has_high_pii and not has_secret:
            final_risk += self.pii_weight
            reason_codes.append("HIGH_CONFIDENCE_PII")

        # Clip to [0, 1]
        final_risk = round(min(final_risk, 1.0), 4)

        # Override if either detector is extremely high risk
        if rule_score >= 0.80 or semantic_score >= 0.75:
            final_risk = max(final_risk, self.final_block)

        # Add injection reason codes
        if rule_score >= 0.80:
            reason_codes.append("RULE_HIGH_RISK")
        if semantic_score >= 0.75:
            reason_codes.append("SEMANTIC_INJECTION")
        if rule_score >= 0.40 or semantic_score >= 0.45:
            if "RULE_HIGH_RISK" not in reason_codes and "SEMANTIC_INJECTION" not in reason_codes:
                reason_codes.append("MEDIUM_RISK_DETECTED")

        return final_risk, reason_codes

    def decide(
        self,
        rule_score: float,
        semantic_score: float,
        pii_entities: list,
        rule_reasons: List[str] = None,
        semantic_reasons: List[str] = None
    ) -> Tuple[str, float, List[str], str]:
        """
        Returns (decision, final_risk, reason_codes, explanation).
        """
        final_risk, reason_codes = self.compute_risk(rule_score, semantic_score, pii_entities)

        # Merge all reason codes
        all_reasons = list(set(
            reason_codes +
            (rule_reasons or []) +
            (semantic_reasons or [])
        ))

        entity_types = [e["type"] for e in pii_entities]

        # Decision logic
        if final_risk >= self.final_block:
            decision = "BLOCK"
            explanation = (
                f"Final risk {final_risk:.2f} exceeds block threshold {self.final_block}. "
                f"Detected: {', '.join(all_reasons) if all_reasons else 'high combined risk'}."
            )

        elif final_risk >= self.final_mask or any(et in SENSITIVE_ENTITIES for et in entity_types):
            decision = "MASK"
            explanation = (
                f"Final risk {final_risk:.2f} or sensitive PII detected. "
                f"Input will be anonymized. Entities: {entity_types if entity_types else 'none'}."
            )

        else:
            decision = "ALLOW"
            explanation = (
                f"Final risk {final_risk:.2f} is below thresholds. "
                "No significant threats or PII detected."
            )

        return decision, final_risk, all_reasons, explanation
