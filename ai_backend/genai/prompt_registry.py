"""
Prompt Registry  (Prompt Engineering)
=====================================
Versioned, named prompt strategies for the clinical reasoning task.

Techniques demonstrated:
  * Role prompting          - persona + scope in the system prompt
  * Zero-shot               - instruction only
  * Few-shot                - worked example(s) before the real case
  * Chain-of-Thought (CoT)  - explicit step framework
  * Structured output       - strict JSON schema contract
  * Self-critique           - model audits its own draft for unsupported claims
  * Guardrails              - never-invent / cite-evidence rules

Select the active version with env var  PROMPT_VERSION  (default: v1_baseline),
so existing behaviour is unchanged unless you opt in.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Callable, Optional

# --------------------------------------------------------------------------
# Shared building blocks
# --------------------------------------------------------------------------

JSON_SCHEMA_BLOCK = """{
  "reasoning_narrative": "string, plain-text clinical reasoning",
  "differential_diagnosis": [
    {"rank": 1, "diagnosis": "string", "probability": 0.0,
     "supporting_evidence": ["string"], "against_evidence": ["string"], "icd_10_code": "string"}
  ],
  "final_diagnosis": {"name": "string", "icd_10_code": "string", "confidence_percent": 0,
                      "severity": "Mild|Moderate|Severe", "emergency_level": "Low|Medium|High"},
  "treatment_plan": {"immediate_actions": ["string"],
                     "medications": [{"name": "string", "dosage": "string", "route": "string",
                                      "frequency": "string", "duration": "string", "precautions": "string"}],
                     "investigations": [{"test": "string", "urgency": "IMMEDIATE|WITHIN 24 HOURS|WITHIN 1 WEEK", "reason": "string"}],
                     "monitoring": ["string"], "follow_up": "string"},
  "uncertainty_analysis": {"overall_confidence": 0, "main_uncertainties": ["string"],
                           "would_change_diagnosis_if": ["string"]},
  "limitations": ["string"]
}"""

GUARDRAILS = """RULES:
1. Use ONLY the evidence supplied. Never invent findings, lab values or history.
2. Cite the specific data point (e.g. "Effusion 0.82") behind each claim.
3. Give a differential of at least 3 diagnoses; do not jump to a conclusion.
4. State confidence (0-100) and what would change your mind.
5. Probabilities in the differential must sum to approximately 1.0.
6. Output a single valid JSON object that matches the schema. No text outside the JSON."""

FEW_SHOT_EXAMPLE = """EXAMPLE (abbreviated)
Evidence: AI: Effusion 0.81, Cardiomegaly 0.64. Symptoms: orthopnea, ankle oedema. SpO2 91%.
Good output:
{"reasoning_narrative": "Effusion (0.81) with cardiomegaly (0.64) plus orthopnea and oedema fits a transudative effusion from heart failure; SpO2 91% shows hypoxaemia.",
 "differential_diagnosis": [
   {"rank": 1, "diagnosis": "Congestive Heart Failure with pleural effusion", "probability": 0.62,
    "supporting_evidence": ["Cardiomegaly 0.64", "orthopnea", "ankle oedema"], "against_evidence": ["no BNP available"], "icd_10_code": "I50.9"},
   {"rank": 2, "diagnosis": "Parapneumonic effusion", "probability": 0.25,
    "supporting_evidence": ["Effusion 0.81"], "against_evidence": ["no fever documented"], "icd_10_code": "J91.8"},
   {"rank": 3, "diagnosis": "Malignant effusion", "probability": 0.13,
    "supporting_evidence": ["Effusion 0.81"], "against_evidence": ["no mass detected"], "icd_10_code": "J91.0"}],
 "final_diagnosis": {"name": "Congestive Heart Failure with pleural effusion", "icd_10_code": "I50.9",
                     "confidence_percent": 62, "severity": "Moderate", "emergency_level": "Medium"}}
"""

SELF_CRITIQUE_BLOCK = """BEFORE ANSWERING, silently audit your draft:
- Is every finding you mention present in the evidence above? Remove any that are not.
- Do probabilities sum to ~1.0? Is the top diagnosis consistent with the cited evidence?
- Did you list at least one piece of against_evidence for the top diagnosis?
Then output only the corrected final JSON."""

ROLE_FULL = (
    "You are an expert clinical AI assistant representing a senior pulmonologist with 20 years of "
    "experience, collaborating with a board-certified radiologist. You reason step by step, "
    "are evidence-based and humble about uncertainty."
)
ROLE_SHORT = "You are a senior pulmonologist AI assistant. Be precise, evidence-based and concise."


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class PromptStrategy:
    """One named, versioned prompt strategy."""
    version        : str
    name           : str
    description    : str
    techniques     : List[str]
    system_prompt  : str
    # Takes the evidence sections (already formatted) and returns the user prompt
    build          : Callable[[Dict[str, str]], str] = field(repr=False, default=None)

    def meta(self) -> Dict:
        return {
            "version": self.version, "name": self.name,
            "description": self.description, "techniques": self.techniques,
            "system_prompt_chars": len(self.system_prompt),
        }


def _evidence_block(s: Dict[str, str]) -> str:
    return (
        f"[AI IMAGE FINDINGS]\n{s['findings']}\n\n"
        f"[RADIOLOGIST NOTES]\n{s['radiologist']}\n\n"
        f"[PATIENT DATA]\n{s['patient']}\n\n"
        f"[PHYSICIAN NOTES]\n{s['clinical']}"
    )


# --------------------------------------------------------------------------
# Strategy builders (v1 is handled by the existing ClinicalPromptBuilder)
# --------------------------------------------------------------------------

def _build_v2_structured(s: Dict[str, str]) -> str:
    """Zero-shot + compact CoT + strict schema. Smallest token footprint."""
    return (
        f"Analyse this chest X-ray case.\n\n{_evidence_block(s)}\n\n"
        "Think through: findings -> correlation with symptoms -> differential -> leading diagnosis "
        "-> uncertainty -> investigations -> treatment.\n\n"
        f"{GUARDRAILS}\n\nSCHEMA:\n{JSON_SCHEMA_BLOCK}"
    )


def _build_v3_fewshot_critique(s: Dict[str, str]) -> str:
    """Few-shot + CoT + schema + self-critique. Highest accuracy, more tokens."""
    return (
        f"Analyse this chest X-ray case.\n\n{FEW_SHOT_EXAMPLE}\n"
        f"NOW THE REAL CASE\n{_evidence_block(s)}\n\n"
        "Reason in these steps: (1) findings (2) clinical significance (3) symptom correlation "
        "(4) differential (5) leading diagnosis (6) conflicting evidence (7) uncertainty "
        "(8) investigations (9) limitations (10) treatment.\n\n"
        f"{SELF_CRITIQUE_BLOCK}\n\n{GUARDRAILS}\n\nSCHEMA:\n{JSON_SCHEMA_BLOCK}"
    )


STRATEGIES: Dict[str, PromptStrategy] = {}


def _register(st: PromptStrategy):
    STRATEGIES[st.version] = st


_register(PromptStrategy(
    version="v1_baseline", name="Baseline 10-step CoT",
    description="Original verbose 10-step framework (existing ClinicalPromptBuilder). Default.",
    techniques=["role", "chain-of-thought", "structured-output", "guardrails"],
    system_prompt="",  # empty => use PHYSICIAN_SYSTEM_PROMPT from clinical_prompts
    build=None,        # empty => use ClinicalPromptBuilder.build_reasoning_prompt
))
_register(PromptStrategy(
    version="v2_structured", name="Compact structured zero-shot",
    description="Short CoT + explicit JSON schema + guardrails. ~50-60% fewer tokens than v1.",
    techniques=["role", "zero-shot", "compact-cot", "structured-output", "guardrails"],
    system_prompt=ROLE_SHORT, build=_build_v2_structured,
))
_register(PromptStrategy(
    version="v3_fewshot_critique", name="Few-shot + self-critique",
    description="Worked example + 10-step CoT + self-critique pass. Best grounding, more tokens.",
    techniques=["role", "few-shot", "chain-of-thought", "self-critique", "structured-output", "guardrails"],
    system_prompt=ROLE_FULL, build=_build_v3_fewshot_critique,
))

DEFAULT_VERSION = "v1_baseline"


def get_active_version() -> str:
    v = os.getenv("PROMPT_VERSION", DEFAULT_VERSION).strip()
    return v if v in STRATEGIES else DEFAULT_VERSION


def get_strategy(version: Optional[str] = None) -> PromptStrategy:
    return STRATEGIES.get(version or get_active_version(), STRATEGIES[DEFAULT_VERSION])


def list_strategies() -> List[Dict]:
    active = get_active_version()
    return [dict(st.meta(), active=(st.version == active)) for st in STRATEGIES.values()]
