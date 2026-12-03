# Start order (3 terminals)

1. **MongoDB** must be running (`mongod`, or `docker compose up mongodb`).
2. **Backend**   : `cd backend && npm install && npm start`          -> http://localhost:5000
3. **AI service**: `cd ai_backend && pip install -r requirements.txt && uvicorn main:app --port 8000`
   (optional - if it is off, uploads/patients still work and the AI step saves a clearly
   labelled "AI Service Unavailable" placeholder instead of failing)
4. **Frontend**  : `cd frontend && npm install && npm run dev`        -> http://localhost:5173

First run: on the login page click the database seed button (or `POST /api/auth/seed`) to create demo users:
doctor@medcausal.com / radiologist@medcausal.com / admin@medcausal.com  (password: password123)

## Workflow
Doctor: register patient -> create case (assign a radiologist, or leave unassigned)
Radiologist: pick case -> upload scan -> AI runs -> submit observation -> Doctor reviews & closes.
Docker alternative: `docker compose up --build`.

## FINAL FIXES INCLUDED
- **Chatbot no longer repeats the same answer.**
  - Intent router rewritten: word-boundary matching (the old one matched "ct" inside "doctor"/"effect"), 17 intents
    (greeting, thanks, confidence, evidence-against, limitations, vitals, allergies, symptoms/history, medication,
    what-if, follow-up, investigations, summary, plain-language, ...).
  - Offline fallback gives a different, case-grounded answer per question (e.g. flags SpO2 < 94%, HR > 100).
  - Asking the same question again returns a short variation + related questions, never an identical copy.
  - With a live LLM: anti-repetition rules in the prompt, plus an automatic retry (higher temperature) if the model parrots an earlier answer.
  - The "LLM offline" notice is shown once per conversation, not on every reply.
  - Test it: `cd ai_backend && python ../verify_chatbot.py`  (no LLM or database needed)
- **EACCES / permission denied on scan upload fixed** (macOS): the AI step reads the scan bytes safely, and the backend
  now repairs permissions on `backend/uploads` at startup and prints the exact fix command if it still cannot write.
- Chat route now also passes the chief complaint and doctor notes to the chatbot as context.
- Removed 24 unused Linux-only `.whl` files from `ai_backend/` (not used by `requirements.txt`).

### Recommended local restart
1. Stop old frontend, Node backend and Python AI processes (old code stays in memory otherwise).
2. `cd backend && npm install && npm start`
3. `cd ai_backend && pip install -r requirements.txt && uvicorn main:app --port 8000`
4. `cd frontend && npm install && npm run dev`
5. Upload a NEW scan, then Run AI (do not reuse a scan from a previous broken run).

### Getting real LLM answers (optional)
Copy `ai_backend/.env.example` to `ai_backend/.env` and set `LLM_PROVIDER` (ollama / openai / gemini) plus the key or
`OLLAMA_MODEL`. For Ollama: `ollama pull qwen2.5` and keep `ollama serve` running. Without it the chatbot still works
using the case-grounded fallback and labels itself "RULE-BASED FALLBACK".
