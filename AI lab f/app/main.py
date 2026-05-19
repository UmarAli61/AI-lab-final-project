"""
main.py
Robust Multilingual Secure LLM Gateway
Pipeline: Input → Language Detection → Rule Detector → Semantic Detector
          → Presidio PII → Policy Engine → Audit Log → JSON Response
"""

import time
import uuid
import yaml
import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

from app.detectors.rule_detector import RuleDetector
from app.detectors.semantic_detector import SemanticDetector
from app.pii.presidio_custom import PresidioCustom
from app.policy.policy_engine import PolicyEngine
from app.utils.language import detect_language
from app.utils.logging import AuditLogger

# ─────────────────────────────────────────────────────────────
# Load config
# ─────────────────────────────────────────────────────────────
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "gateway_config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

# ─────────────────────────────────────────────────────────────
# Initialize all modules
# ─────────────────────────────────────────────────────────────
t = CONFIG.get("thresholds", {})

rule_detector     = RuleDetector(
    threshold_block=t.get("rule_block", 0.80),
    threshold_warn=t.get("rule_warn", 0.40)
)
semantic_detector = SemanticDetector(
    semantic_block=t.get("semantic_block", 0.75),
    semantic_warn=t.get("semantic_warn", 0.45)
)
presidio          = PresidioCustom()
policy_engine     = PolicyEngine(config=CONFIG)
audit_logger      = AuditLogger(
    log_file=CONFIG.get("logging", {}).get("log_file", "results/audit_log.jsonl"),
    enabled=CONFIG.get("logging", {}).get("enabled", True)
)

# ─────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Secure LLM Gateway",
    description=(
        "Robust Multilingual Security Gateway for LLM Applications. "
        "Detects prompt injection, jailbreaks, PII leakage, and multilingual attacks."
    ),
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": exc.errors(),
            "message": "Invalid format. In the Swagger UI body, please use the correct JSON template format: { \"text\": \"your prompt here\" }"
        }
    )


# ─────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    text: str
    input_id: Optional[str] = None
    user_id: Optional[str] = "anonymous"

class AnalyzeResponse(BaseModel):
    input_id: str
    language: str
    rule_score: float
    semantic_score: float
    pii_entities: list
    composite_entities: list
    final_risk: float
    decision: str
    safe_text: Optional[str]
    reason_codes: List[str]
    explanation: str
    latency_ms: dict


# ─────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────
@app.get("/")
def health_check():
    """Return status information (no GUI as requested)."""
    return {
        "name": "Robust Multilingual Secure LLM Gateway",
        "status": "running",
        "endpoints": ["/analyze", "/health", "/logs", "/config"]
    }

@app.get("/health")
def health():
    return {"status": "healthy", "version": "2.0.0"}

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    total_start = time.time()
    latency = {}

    input_id = request.input_id or f"case_{uuid.uuid4().hex[:6]}"
    text = request.text.strip()
    user_id = request.user_id or "anonymous"

    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    # Step 1: Language Detection
    t0 = time.time()
    language = detect_language(text)
    latency["language_detection_ms"] = round((time.time() - t0) * 1000, 2)

    # Step 2: Rule-Based Detection
    t1 = time.time()
    rule_score, rule_reasons = rule_detector.score(text)
    latency["rule_detection_ms"] = round((time.time() - t1) * 1000, 2)

    # Step 3: Semantic / ML Detection
    t2 = time.time()
    semantic_score, semantic_reasons = semantic_detector.score(text)
    latency["semantic_detection_ms"] = round((time.time() - t2) * 1000, 2)

    # Step 4: PII Detection & Anonymization
    t3 = time.time()
    pii_entities, anonymized_text, composite_entities, pii_risk = presidio.analyze_and_anonymize(text)
    latency["presidio_ms"] = round((time.time() - t3) * 1000, 2)

    # Step 5: Policy Decision
    t4 = time.time()
    decision, final_risk, reason_codes, explanation = policy_engine.decide(
        rule_score=rule_score,
        semantic_score=semantic_score,
        pii_entities=pii_entities,
        rule_reasons=rule_reasons,
        semantic_reasons=semantic_reasons
    )
    latency["policy_ms"] = round((time.time() - t4) * 1000, 2)
    latency["total_ms"] = round((time.time() - total_start) * 1000, 2)

    # Step 6: Determine safe_text
    if decision == "BLOCK":
        safe_text = None
    elif decision == "MASK":
        safe_text = anonymized_text
    else:
        safe_text = text

    # Step 7: Audit Logging
    audit_record = {
        "input_id": input_id,
        "user_id": user_id,
        "language": language,
        "rule_score": rule_score,
        "semantic_score": semantic_score,
        "pii_count": len(pii_entities),
        "pii_types": [e["type"] for e in pii_entities],
        "composite_entities": composite_entities,
        "final_risk": final_risk,
        "decision": decision,
        "reason_codes": reason_codes,
        "safe_text": safe_text,
        "latency_ms": latency
    }
    audit_logger.log(audit_record)

    return AnalyzeResponse(
        input_id=input_id,
        language=language,
        rule_score=rule_score,
        semantic_score=semantic_score,
        pii_entities=pii_entities,
        composite_entities=composite_entities,
        final_risk=final_risk,
        decision=decision,
        safe_text=safe_text,
        reason_codes=reason_codes,
        explanation=explanation,
        latency_ms=latency
    )


@app.get("/logs")
def get_logs(last_n: int = 20):
    """Return the last N audit log entries."""
    logs = audit_logger.read_logs(last_n=last_n)
    return {"count": len(logs), "logs": logs}


@app.get("/config")
def get_config():
    """Return current gateway configuration."""
    return CONFIG
