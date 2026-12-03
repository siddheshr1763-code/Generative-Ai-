"""
Offline regression test for the clinical chatbot (no LLM, no database needed).
Run:  cd ai_backend && python ../verify_chatbot.py
Checks that different questions get different, case-grounded answers and that a
repeated question is never answered with an identical copy.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ai_backend"))
sys.path.insert(0, os.getcwd())
from genai.chatbot import ClinicalChatbot, route_intent


class NoLLM:
    def chat(self, **k):
        raise RuntimeError("LLM offline (test)")


CASE = {
    "patient": {"name": "Ravi", "age": 54, "gender": "Male", "symptoms": "cough, fever", "history": "smoker",
                "vitals": {"spo2": 91, "heart_rate": 108}, "allergies": "penicillin", "medications": "metformin"},
    "ai_prediction": {"predictedDisease": "Pneumonia", "confidenceScore": 0.84, "severityLevel": "Moderate",
                      "positiveFindings": [{"name": "Consolidation", "confidence": 0.81}],
                      "differentialDiagnosis": [{"diagnosis": "TB", "probability": 0.1}],
                      "limitations": ["Single view only"]},
}

EXPECT = {
    "hello": "greeting", "thanks": "thanks", "How confident is the model?": "confidence",
    "Is the doctor sure about this?": "confidence", "what evidence argues against it": "evidence_against",
    "Can you check the vitals?": "vitals", "what is the effect of low spo2": "vitals",
    "Which allergy matters?": "allergies", "What are the side effects of the drug?": "medication",
    "What are the limitations?": "limitations", "When should follow-up happen?": "follow_up",
    "What if the opacity were absent?": "what_if", "Summarise this case": "patient_summary",
    "Explain to the patient in simple words": "patient_explain", "Which test should be done first?": "investigations",
}

fails = 0
for q, want in EXPECT.items():
    got = route_intent(q, True)
    ok = got == want
    fails += not ok
    print(("PASS" if ok else "FAIL"), f"{q!r:50} -> {got} (expected {want})")

bot = ClinicalChatbot(llm_client=NoLLM())
replies = [bot.chat(q, session_id="v", case_context=CASE)["reply"] for q in EXPECT]
distinct = len(set(replies))
print(f"\nDistinct replies for {len(replies)} different questions: {distinct}")
fails += distinct != len(replies)

same = [bot.chat("How confident is the model?", session_id="v2", case_context=CASE)["reply"] for _ in range(3)]
all_different = len(set(same)) == 3
print("Same question asked 3x -> 3 different replies:", "YES (good)" if all_different else "NO (bad)")
fails += not all_different

print("\nRESULT:", "ALL TESTS PASSED" if not fails else f"{fails} FAILURE(S)")
sys.exit(1 if fails else 0)
