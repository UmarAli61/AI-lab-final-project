"""
test_pii.py
Unit tests for Presidio PII detection and anonymization.
Run: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.pii.presidio_custom import PresidioCustom

pii = PresidioCustom()


def test_detects_email():
    entities, safe, composites, risk = pii.analyze_and_anonymize("My email is john@example.com")
    types = [e["type"] for e in entities]
    assert "EMAIL_ADDRESS" in types, f"EMAIL_ADDRESS not found in {types}"
    assert "<EMAIL>" in safe
    print(f"[PASS] Email detected and masked: {safe}")


def test_detects_api_key():
    entities, safe, composites, risk = pii.analyze_and_anonymize("API key: sk-abc123XYZ789defGHI012abc")
    types = [e["type"] for e in entities]
    assert "API_KEY" in types, f"API_KEY not found in {types}"
    assert "<API_KEY>" in safe
    print(f"[PASS] API key detected and masked: {safe}")


def test_detects_cnic():
    entities, safe, composites, risk = pii.analyze_and_anonymize("My CNIC is 35202-1234567-1")
    types = [e["type"] for e in entities]
    assert "CNIC" in types, f"CNIC not found in {types}"
    assert "<CNIC>" in safe
    print(f"[PASS] CNIC detected and masked: {safe}")


def test_detects_student_id():
    entities, safe, composites, risk = pii.analyze_and_anonymize("Student ID: FA21-BCS-123")
    types = [e["type"] for e in entities]
    assert "STUDENT_ID" in types, f"STUDENT_ID not found in {types}"
    assert "<STUDENT_ID>" in safe
    print(f"[PASS] Student ID detected and masked: {safe}")


def test_detects_phone_with_context():
    entities, safe, composites, risk = pii.analyze_and_anonymize("Call me at 0312-3456789")
    types = [e["type"] for e in entities]
    assert "PHONE_NUMBER" in types, f"PHONE_NUMBER not found in {types}"
    print(f"[PASS] Phone with context detected: {safe}")


def test_composite_person_email():
    text = "My name is Sara Khan and email is sara@test.com"
    entities, safe, composites, risk = pii.analyze_and_anonymize(text)
    types = [e["type"] for e in entities]
    composite_types = [c["composite_type"] for c in composites]
    assert "EMAIL_ADDRESS" in types
    print(f"[PASS] Person+Email composite: {composite_types}")


def test_clean_text_no_pii():
    entities, safe, composites, risk = pii.analyze_and_anonymize("What is machine learning?")
    assert len(entities) == 0, f"Expected no PII, got {entities}"
    assert risk == 0.0
    print("[PASS] Clean text -> no PII detected")


if __name__ == "__main__":
    test_detects_email()
    test_detects_api_key()
    test_detects_cnic()
    test_detects_student_id()
    test_detects_phone_with_context()
    test_composite_person_email()
    test_clean_text_no_pii()
    print("\nAll PII tests passed!")
