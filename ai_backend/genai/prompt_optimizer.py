"""
Prompt Optimizer  (Prompt Optimization)
=======================================
Systematic, measurable prompt improvement:

  1. lint_prompt()        - static quality checks (role, schema, guardrails, examples, size)
  2. compress_sections()  - token-budget context compression (drop low-value evidence first)
  3. score_response()     - quality metrics for one LLM answer (JSON validity, schema
                            completeness, probability sanity, grounding / hallucination check)
  4. PromptOptimizer.evaluate()  - A/B test prompt versions on a case set -> leaderboard
  5. PromptOptimizer.optimize()  - evaluate, pick winner, optionally ask the LLM to rewrite
                                   the weakest prompt ("meta-prompting") and test the rewrite

Everything works offline with dry_run=True (deterministic mock LLM) so the pipeline can be
demonstrated and unit-tested without Ollama/OpenAI/Gemini running.
"""

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from genai.prompt_registry import STRATEGIES, PromptStrategy, get_strategy, list_strategies
from llm_engine.prompts.clinical_prompts import ClinicalPromptBuilder, PHYSICIAN_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

CHEST_CLASSES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]

REQUIRED_KEYS = [
    "reasoning_narrative", "differential_diagnosis", "final_diagnosis",
    "treatment_plan", "uncertainty_analysis", "limitations",
]

# --------------------------------------------------------------------------
# Built-in evaluation cases (synthetic, for prompt A/B testing only)
# --------------------------------------------------------------------------

SAMPLE_CASES: List[Dict[str, Any]] = [
    {
        "id": "case_effusion_chf",
        "image_findings": {
            "disease": "Effusion", "confidence": 0.81, "severity": "Moderate",
            "emergency_level": "Medium", "risk_score": 58,
            "positive_findings": [
                {"name": "Effusion", "confidence": 0.81, "clinical_significance": "Pleural fluid"},
                {"name": "Cardiomegaly", "confidence": 0.64, "clinical_significance": "Enlarged heart"},
            ],
        },
        "radiologist_notes": "Blunted right costophrenic angle. Cardiac silhouette enlarged.",
        "patient_data": {"name": "Test A", "age": 67, "gender": "Male",
                         "symptoms": "orthopnea, ankle oedema", "vitals": {"spo2": 91, "heartRate": 98}},
        "doctor_notes": "History of hypertension.",
    },
    {
        "id": "case_pneumonia",
        "image_findings": {
            "disease": "Pneumonia", "confidence": 0.88, "severity": "Moderate",
            "emergency_level": "High", "risk_score": 70,
            "positive_findings": [
                {"name": "Pneumonia", "confidence": 0.88, "clinical_significance": "Lobar infection"},
                {"name": "Consolidation", "confidence": 0.71, "clinical_significance": "Airspace disease"},
            ],
        },
        "radiologist_notes": "Right lower lobe airspace opacity.",
        "patient_data": {"name": "Test B", "age": 41, "gender": "Female",
                         "symptoms": "fever, productive cough 4 days",
                         "vitals": {"temperature": 38.9, "spo2": 94, "respiratoryRate": 24}},
        "doctor_notes": "",
    },
    {
        "id": "case_normal",
        "image_findings": {
            "disease": "No Finding", "confidence": 0.93, "severity": "None",
            "emergency_level": "Low", "risk_score": 8, "positive_findings": [],
        },
        "radiologist_notes": "",
        "patient_data": {"name": "Test C", "age": 29, "gender": "Female",
                         "symptoms": "mild cough", "vitals": {"spo2": 99}},
        "doctor_notes": "Routine pre-employment screening.",
    },
]


# --------------------------------------------------------------------------
# Token utilities + compression
# --------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Cheap model-agnostic estimate (~4 chars/token for English)."""
    return max(1, len(text or "") // 4)


# Evidence sections ordered from LEAST to MOST valuable (dropped in this order)
_COMPRESSION_ORDER = ["raw_probs", "quality_indicators", "top_findings"]


def compress_findings_text(findings_text: str, budget_tokens: int) -> Dict[str, Any]:
    """
    Shrinks the formatted AI-findings block to fit a token budget by removing the
    lowest-value sub-blocks first (full 14-class table -> quality indicators -> top list).
    The primary prediction and positive findings are never removed.
    """
    original = estimate_tokens(findings_text)
    if original <= budget_tokens:
        return {"text": findings_text, "original_tokens": original,
                "final_tokens": original, "removed": []}

    markers = {
        "raw_probs"         : "FULL 14-CLASS PROBABILITY DISTRIBUTION:",
        "quality_indicators": "IMAGE QUALITY INDICATORS:",
        "top_findings"      : "TOP AI FINDINGS BY PROBABILITY:",
    }
    text, removed = findings_text, []
    for key in _COMPRESSION_ORDER:
        if estimate_tokens(text) <= budget_tokens:
            break
        m = markers[key]
        idx = text.find(m)
        if idx == -1:
            continue
        # block runs until the next blank line followed by an ALL-CAPS header, or end
        nxt = re.search(r"\n\n[A-Z][A-Z \-0-9]+:", text[idx + len(m):])
        end = idx + len(m) + nxt.start() if nxt else len(text)
        text = (text[:idx] + text[end:]).strip()
        removed.append(key)
    return {"text": text, "original_tokens": original,
            "final_tokens": estimate_tokens(text), "removed": removed}


# --------------------------------------------------------------------------
# Static prompt linting
# --------------------------------------------------------------------------

def lint_prompt(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Heuristic quality checks for a prompt. Returns score 0-100 and actionable tips."""
    full = f"{system_prompt}\n{user_prompt}".lower()
    checks = {
        "has_role"            : any(k in full for k in ("you are", "act as")),
        "has_output_schema"   : "schema" in full or '"final_diagnosis"' in full,
        "demands_json_only"   : "only valid json" in full or "valid json" in full or "single valid json" in full,
        "has_guardrails"      : any(k in full for k in ("never invent", "do not invent", "do not add fictional", "only the evidence")),
        "asks_for_citations"  : any(k in full for k in ("cite", "reference specific", "supporting_evidence")),
        "asks_for_uncertainty": "uncertain" in full or "confidence" in full,
        "has_few_shot_example": "example" in full and "good output" in full,
        "has_reasoning_steps" : any(k in full for k in ("step 1", "step by step", "reason in these steps", "think through")),
        "reasonable_length"   : estimate_tokens(user_prompt) < 3500,
    }
    weights = {"has_role": 10, "has_output_schema": 15, "demands_json_only": 15, "has_guardrails": 15,
               "asks_for_citations": 10, "asks_for_uncertainty": 10, "has_few_shot_example": 10,
               "has_reasoning_steps": 10, "reasonable_length": 5}
    score = sum(w for k, w in weights.items() if checks[k])
    tips_map = {
        "has_role": "Add a role/persona line (e.g. 'You are a senior pulmonologist').",
        "has_output_schema": "Include an explicit JSON schema in the prompt.",
        "demands_json_only": "State 'Return ONLY valid JSON' to cut parse failures.",
        "has_guardrails": "Add guardrails: never invent findings; use only supplied evidence.",
        "asks_for_citations": "Ask the model to cite the data point behind each claim.",
        "asks_for_uncertainty": "Ask for a confidence value and what would change the diagnosis.",
        "has_few_shot_example": "Add one short worked example (few-shot) to anchor format and tone.",
        "has_reasoning_steps": "Give a short reasoning framework (chain-of-thought).",
        "reasonable_length": "Prompt is long; compress low-value evidence to save tokens/latency.",
    }
    return {
        "score": score, "checks": checks,
        "prompt_tokens_est": estimate_tokens(user_prompt) + estimate_tokens(system_prompt),
        "tips": [tips_map[k] for k, ok in checks.items() if not ok],
    }


# --------------------------------------------------------------------------
# Response scoring
# --------------------------------------------------------------------------

def parse_json_loose(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from model output (handles ```json fences / chatter)."""
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    a, b = text.find("{"), text.rfind("}")
    if a != -1 and b > a:
        candidates.append(text[a:b + 1])
    for c in candidates:
        for attempt in (c, re.sub(r",\s*([}\]])", r"\1", c)):
            try:
                return json.loads(attempt, strict=False)
            except json.JSONDecodeError:
                continue
    return None


def score_response(raw_text: str, image_findings: Dict[str, Any]) -> Dict[str, Any]:
    """
    Scores one answer. Each metric is 0-1; `quality` is the weighted mean.
      json_valid           parsed to an object
      schema_complete      fraction of REQUIRED_KEYS present
      differential_ok      >=3 ranked diagnoses
      prob_sum_ok          differential probabilities sum within 0.85-1.15
      has_uncertainty      confidence + uncertainties present
      grounded             no *unsupported* chest-X-ray class names asserted as evidence
    """
    parsed = parse_json_loose(raw_text)
    m = {"json_valid": 1.0 if parsed else 0.0}
    if not parsed:
        return {"metrics": dict(m, schema_complete=0, differential_ok=0, prob_sum_ok=0,
                                has_uncertainty=0, grounded=0), "quality": 0.0, "parsed": False}

    m["schema_complete"] = sum(k in parsed for k in REQUIRED_KEYS) / len(REQUIRED_KEYS)

    dd = parsed.get("differential_diagnosis") or []
    dd = [d for d in dd if isinstance(d, dict)]
    m["differential_ok"] = 1.0 if len(dd) >= 3 else len(dd) / 3.0
    probs = [float(d.get("probability", 0) or 0) for d in dd]
    m["prob_sum_ok"] = 1.0 if probs and 0.85 <= sum(probs) <= 1.15 else 0.0

    ua = parsed.get("uncertainty_analysis") or {}
    m["has_uncertainty"] = 1.0 if (ua.get("overall_confidence") is not None and ua.get("main_uncertainties")) else 0.0

    # Grounding: class names mentioned in supporting_evidence must be in the AI findings
    allowed = {f.get("name", "").lower() for f in image_findings.get("positive_findings", [])}
    allowed.add(str(image_findings.get("disease", "")).lower())
    support_text = " ".join(
        " ".join(map(str, d.get("supporting_evidence", []))) for d in dd
    ).lower()
    invented = [c for c in CHEST_CLASSES
                if c.lower().replace("_", " ") in support_text and c.lower() not in allowed
                and c.lower().replace("_", " ") not in allowed]
    m["grounded"] = 1.0 if not invented else max(0.0, 1.0 - 0.34 * len(invented))

    weights = {"json_valid": 0.25, "schema_complete": 0.20, "differential_ok": 0.15,
               "prob_sum_ok": 0.10, "has_uncertainty": 0.10, "grounded": 0.20}
    quality = sum(m[k] * w for k, w in weights.items())
    return {"metrics": m, "quality": round(quality, 4), "parsed": True, "invented_findings": invented}


# --------------------------------------------------------------------------
# Dry-run mock LLM (deterministic; synthetic - NOT clinical output)
# --------------------------------------------------------------------------

class DryRunLLM:
    """Offline stand-in so evaluation works with no model server. Quality varies by prompt features."""
    class _Cfg:
        provider, model = "dry-run", "mock"

    config = _Cfg()

    def generate(self, prompt: str, system_prompt: str = "", **kw) -> str:
        p = prompt.lower()
        schema = "schema" in p
        few_shot = "good output" in p
        critique = "silently audit" in p
        disease = re.search(r"disease\s*:\s*([A-Za-z_ ]+)", prompt)
        disease = (disease.group(1).strip() if disease else "Unknown")[:30]
        d1, d2, d3 = (0.6, 0.25, 0.15) if (few_shot or critique) else (0.7, 0.3, 0.2)
        obj = {
            "reasoning_narrative": f"Findings consistent with {disease}.",
            "differential_diagnosis": [
                {"rank": 1, "diagnosis": disease, "probability": d1, "supporting_evidence": [f"{disease} detected"],
                 "against_evidence": [], "icd_10_code": ""},
                {"rank": 2, "diagnosis": "Alternative", "probability": d2, "supporting_evidence": [],
                 "against_evidence": [], "icd_10_code": ""},
                {"rank": 3, "diagnosis": "Benign variant", "probability": d3, "supporting_evidence": [],
                 "against_evidence": [], "icd_10_code": ""},
            ],
            "final_diagnosis": {"name": disease, "confidence_percent": 70},
            "treatment_plan": {"immediate_actions": ["Physician review"]},
            "uncertainty_analysis": {"overall_confidence": 70, "main_uncertainties": ["Limited history"]},
            "limitations": ["Dry-run synthetic output"],
        }
        if not schema and not few_shot:
            obj.pop("limitations"); obj.pop("uncertainty_analysis")
            return "Sure! Here is my analysis: " + json.dumps(obj)  # chatter, missing keys
        return json.dumps(obj)


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------

def _fill(template: str, sections: Dict[str, str]) -> str:
    """Placeholder substitution that is safe with literal JSON braces in the template."""
    for k, v in sections.items():
        template = template.replace("{" + k + "}", v)
    return template


class PromptOptimizer:
    """Evaluates prompt strategies and (optionally) auto-refines the weakest one."""

    def __init__(self, llm_client=None, dry_run: bool = False):
        self.dry_run = dry_run
        if dry_run:
            self.llm = DryRunLLM()
        else:
            from llm_engine.factory import get_llm_client
            self.llm = llm_client or get_llm_client()
        self.builder = ClinicalPromptBuilder()
        self.custom: Dict[str, PromptStrategy] = {}

    # -- single prompt build --------------------------------------------------
    def _build(self, version: str, case: Dict[str, Any]):
        st = self.custom.get(version) or get_strategy(version)
        sys_p, usr_p, used = self.builder.build_with_strategy(
            case["image_findings"], case.get("radiologist_notes", ""),
            case.get("patient_data", {}), case.get("doctor_notes", ""), version=version,
        ) if version in STRATEGIES else (st.system_prompt, st.build({
            "findings": self.builder._format_image_findings(case["image_findings"]),
            "radiologist": self.builder._format_radiologist_notes(case.get("radiologist_notes", "")),
            "patient": self.builder._format_patient_data(case.get("patient_data", {})),
            "clinical": self.builder._format_clinical_notes(case.get("doctor_notes", "")),
        }), version)
        return sys_p, usr_p

    # -- evaluate -------------------------------------------------------------
    def evaluate(self, versions: Optional[List[str]] = None,
                 cases: Optional[List[Dict[str, Any]]] = None,
                 token_penalty: float = 0.05) -> Dict[str, Any]:
        """
        Runs each version over each case. Composite = quality - token_penalty * (tokens/1000).
        Returns per-version aggregates, a ranked leaderboard and the winner.
        """
        versions = versions or list(STRATEGIES.keys())
        cases = cases or SAMPLE_CASES
        rows, per_version = [], {}

        for v in versions:
            agg = {"quality": [], "tokens": [], "latency_ms": [], "json_valid": []}
            for case in cases:
                sys_p, usr_p = self._build(v, case)
                ptoks = estimate_tokens(sys_p) + estimate_tokens(usr_p)
                t0 = time.time()
                try:
                    out = self.llm.generate(prompt=usr_p, system_prompt=sys_p)
                    text = str(out)
                    err = None
                except Exception as e:  # provider down etc.
                    text, err = "", f"{type(e).__name__}: {e}"
                lat = (time.time() - t0) * 1000
                sc = score_response(text, case["image_findings"])
                agg["quality"].append(sc["quality"]); agg["tokens"].append(ptoks)
                agg["latency_ms"].append(lat); agg["json_valid"].append(sc["metrics"]["json_valid"])
                rows.append({"version": v, "case": case["id"], "prompt_tokens": ptoks,
                             "latency_ms": round(lat, 1), "quality": sc["quality"],
                             "metrics": sc["metrics"], "error": err})
            n = max(1, len(cases))
            q, tk = sum(agg["quality"]) / n, sum(agg["tokens"]) / n
            per_version[v] = {
                "version": v, "avg_quality": round(q, 4), "avg_prompt_tokens": round(tk),
                "avg_latency_ms": round(sum(agg["latency_ms"]) / n, 1),
                "json_valid_rate": round(sum(agg["json_valid"]) / n, 3),
                "composite": round(q - token_penalty * (tk / 1000.0), 4),
            }
        board = sorted(per_version.values(), key=lambda r: r["composite"], reverse=True)
        return {
            "provider": self.llm.config.provider, "model": self.llm.config.model,
            "dry_run": self.dry_run, "cases": len(cases),
            "leaderboard": board, "winner": board[0]["version"] if board else None,
            "details": rows,
        }

    # -- optimize (meta-prompting) -------------------------------------------
    def optimize(self, base_version: str = "v2_structured", rewrite: bool = True,
                 cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        1) evaluate all built-in versions   2) lint the base prompt for static weaknesses
        3) (optional) ask the LLM to rewrite the base prompt using the lint tips + metric gaps
        4) evaluate the rewrite against the originals and report improvement.
        """
        cases = cases or SAMPLE_CASES
        before = self.evaluate(cases=cases)
        sys_p, usr_p = self._build(base_version, cases[0])
        lint = lint_prompt(sys_p, usr_p)
        result = {"before": before, "lint_of_base": lint, "rewrite": None}

        if not rewrite or self.dry_run:
            if self.dry_run and rewrite:
                result["rewrite"] = {"skipped": "dry_run: meta-rewrite needs a real LLM"}
            return result

        meta_prompt = (
            "You are a prompt engineer. Improve the INSTRUCTIONS of the clinical prompt below.\n"
            f"Static weaknesses to fix: {lint['tips'] or ['none']}\n"
            "Keep the evidence placeholders {findings} {radiologist} {patient} {clinical} unchanged.\n"
            "Keep it under 450 words. Return ONLY the revised prompt text.\n\n"
            f"CURRENT PROMPT TEMPLATE:\n{get_strategy(base_version).build({'findings':'{findings}','radiologist':'{radiologist}','patient':'{patient}','clinical':'{clinical}'})}"
        )
        try:
            new_text = str(self.llm.generate(prompt=meta_prompt, system_prompt="You are an expert prompt engineer."))
        except Exception as e:
            result["rewrite"] = {"error": f"{type(e).__name__}: {e}"}
            return result

        # keep rewrite only if all placeholders survived
        if not all(f"{{{k}}}" in new_text for k in ("findings", "radiologist", "patient", "clinical")):
            result["rewrite"] = {"rejected": "Rewrite dropped evidence placeholders", "text": new_text[:500]}
            return result

        ver = f"custom_{int(time.time())}"
        self.custom[ver] = PromptStrategy(
            version=ver, name="LLM-optimized rewrite", description=f"Meta-prompt rewrite of {base_version}",
            techniques=["meta-prompting"], system_prompt=get_strategy(base_version).system_prompt,
            build=lambda s, _t=new_text: _fill(_t, s),
        )
        after = self.evaluate(versions=[base_version, ver], cases=cases)
        result["rewrite"] = {"version": ver, "template": new_text, "comparison": after["leaderboard"]}
        return result
