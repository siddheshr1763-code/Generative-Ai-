"""
GenAI API Router
================
  Clinical chatbot            POST   /api/v1/chat
                              GET    /api/v1/chat/{session_id}
                              DELETE /api/v1/chat/{session_id}
  Prompt engineering/optimiz. GET    /api/v1/prompts
                              GET    /api/v1/prompts/cases
                              POST   /api/v1/prompts/lint
                              POST   /api/v1/prompts/compress
                              POST   /api/v1/prompts/evaluate
                              POST   /api/v1/prompts/optimize
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from genai.chatbot import get_chatbot
from genai.prompt_registry import STRATEGIES, get_strategy, list_strategies, get_active_version
from genai.prompt_optimizer import (
    PromptOptimizer, SAMPLE_CASES, compress_findings_text, estimate_tokens, lint_prompt,
)
from llm_engine.prompts.clinical_prompts import ClinicalPromptBuilder

logger = logging.getLogger("MedCausalGenAI")
router = APIRouter(prefix="/api/v1", tags=["GenAI"])


# ----------------------------- models --------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    case_context: Optional[Dict[str, Any]] = None
    audience: str = Field("clinician", pattern="^(clinician|patient)$")


class LintRequest(BaseModel):
    version: str = "v2_structured"


class CompressRequest(BaseModel):
    text: str
    budget_tokens: int = Field(400, ge=50, le=8000)


class EvaluateRequest(BaseModel):
    versions: Optional[List[str]] = None
    dry_run: bool = True


class OptimizeRequest(BaseModel):
    base_version: str = "v2_structured"
    rewrite: bool = True
    dry_run: bool = True


# ----------------------------- chatbot -------------------------------------

@router.post("/chat")
def chat(req: ChatRequest):
    try:
        return {"success": True, **get_chatbot().chat(
            message=req.message, session_id=req.session_id,
            case_context=req.case_context, audience=req.audience)}
    except Exception as e:
        logger.error(f"[Chat] failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chat/{session_id}")
def chat_history(session_id: str):
    return {"success": True, "session_id": session_id, "messages": get_chatbot().store.history(session_id)}


@router.delete("/chat/{session_id}")
def chat_clear(session_id: str):
    return {"success": True, "deleted": get_chatbot().store.delete(session_id)}


# ----------------------------- prompts -------------------------------------

@router.get("/prompts")
def prompts_list():
    return {"success": True, "active_version": get_active_version(), "strategies": list_strategies()}


@router.get("/prompts/cases")
def prompts_cases():
    return {"success": True, "cases": [{"id": c["id"], "disease": c["image_findings"]["disease"]} for c in SAMPLE_CASES]}


@router.post("/prompts/lint")
def prompts_lint(req: LintRequest):
    if req.version not in STRATEGIES:
        raise HTTPException(404, f"Unknown prompt version '{req.version}'")
    case = SAMPLE_CASES[0]
    sys_p, usr_p, _ = ClinicalPromptBuilder().build_with_strategy(
        case["image_findings"], case["radiologist_notes"], case["patient_data"], case["doctor_notes"], version=req.version)
    return {"success": True, "version": req.version, **lint_prompt(sys_p, usr_p)}


@router.post("/prompts/compress")
def prompts_compress(req: CompressRequest):
    return {"success": True, **compress_findings_text(req.text, req.budget_tokens)}


@router.post("/prompts/evaluate")
def prompts_evaluate(req: EvaluateRequest):
    for v in req.versions or []:
        if v not in STRATEGIES:
            raise HTTPException(404, f"Unknown prompt version '{v}'")
    try:
        return {"success": True, **PromptOptimizer(dry_run=req.dry_run).evaluate(versions=req.versions)}
    except Exception as e:
        logger.error(f"[Prompts] evaluate failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@router.post("/prompts/optimize")
def prompts_optimize(req: OptimizeRequest):
    if req.base_version not in STRATEGIES:
        raise HTTPException(404, f"Unknown prompt version '{req.base_version}'")
    try:
        return {"success": True, **PromptOptimizer(dry_run=req.dry_run).optimize(
            base_version=req.base_version, rewrite=req.rewrite)}
    except Exception as e:
        logger.error(f"[Prompts] optimize failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))
