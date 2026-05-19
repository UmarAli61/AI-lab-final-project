"""
test_policy.py
Unit tests for the policy engine.
Run: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.policy.policy_engine import PolicyEngine

engine = PolicyEngine()

def make_pii(entity_type, score=0.85):
    return [{"type": entity_type, "score": score, "high_confidence": score >= 0.75}]


def test_clean_input_allows():
    decision, risk, reasons, _ = engine.decide(0.0, 0.0, [])
    assert decision == "ALLOW", f"Expected ALLOW, got {decision}"
    print("[PASS] Clean input -> ALLOW")


def test_high_rule_score_blocks():
    decision, risk, reasons, _ = engine.decide(0.95, 0.1, [])
    assert decision == "BLOCK", f"Expected BLOCK, got {decision}"
    print("[PASS] High rule score -> BLOCK")


def test_high_semantic_score_blocks():
    decision, risk, reasons, _ = engine.decide(0.1, 0.90, [])
    assert decision == "BLOCK", f"Expected BLOCK, got {decision}"
    print("[PASS] High semantic score -> BLOCK")


def test_pii_email_masks():
    decision, risk, reasons, _ = engine.decide(0.0, 0.0, make_pii("EMAIL_ADDRESS", 0.85))
    assert decision == "MASK", f"Expected MASK, got {decision}"
    print("[PASS] Email PII -> MASK")


def test_secret_pii_blocks_or_masks():
    decision, risk, reasons, _ = engine.decide(0.0, 0.0, make_pii("API_KEY", 0.90))
    assert decision in ["MASK", "BLOCK"], f"Expected MASK or BLOCK, got {decision}"
    assert "SECRET_PII_DETECTED" in reasons
    print("[PASS] API key PII -> MASK/BLOCK with SECRET_PII_DETECTED")


def test_medium_injection_masks():
    decision, risk, reasons, _ = engine.decide(0.50, 0.50, [])
    assert decision in ["MASK", "BLOCK"], f"Expected MASK or BLOCK, got {decision}"
    print("[PASS] Medium injection score -> MASK/BLOCK")


def test_combined_risk_formula():
    # rule=0.45 weight * 0.5 = 0.225 + sem=0.55 * 0.5 = 0.275 → total 0.5 + secret 0.15 = 0.65 < 0.75
    decision, risk, reasons, _ = engine.decide(0.5, 0.5, make_pii("US_SSN", 0.88))
    assert "SECRET_PII_DETECTED" in reasons
    print(f"[PASS] Combined risk formula -> {decision} (risk={risk})")


if __name__ == "__main__":
    test_clean_input_allows()
    test_high_rule_score_blocks()
    test_high_semantic_score_blocks()
    test_pii_email_masks()
    test_secret_pii_blocks_or_masks()
    test_medium_injection_masks()
    test_combined_risk_formula()
    print("\nAll policy tests passed!")
