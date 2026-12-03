# MedCausal AI 🩺

> **AI-Powered Multi-Modal Causal Diagnostic Platform for Hospitals.**

MedCausal AI is a production-ready medical platform designed to assist clinicians by integrating multiple diagnostic modalities (Chest X-rays, Brain MRIs, ECGs, Lab Reports, Clinical Text) into a unified patient diagnostic graph. It moves beyond standard black-box machine learning models by incorporating **Causal Inference (Causal DAGs, Backdoor Adjustments, Counterfactual Sliders)** to reduce hospital selection bias and let doctors query "What-if" scenarios interactively.

---

## 📂 Project Architecture

```
multidiagonostic-agent/
├── docker-compose.yml       # Docker orchestrator
├── verify_apis.py           # Unit testing suite
├── verify_genai.py          # Offline tests for chatbot + prompt optimization
├── backend/                 # Node.js + Express + WebSockets API
│   ├── models/              # Mongoose schemas (User, Patient, Report, Log)
│   ├── routes/              # Express API endpoints
│   ├── middleware/          # JWT and RBAC checks
│   └── server.js            # Node Entry point
├── ai_backend/              # FastAPI Python AI Services
│   ├── requirements.txt     # Python packages
│   ├── main.py              # FastAPI endpoints
│   ├── models_hub.py        # Modality Neural Net simulators (cv2 heatmaps)
│   ├── causal_engine.py     # Causal DAG and Backdoor adjustments
│   ├── agents_workflow.py   # LangGraph StateGraph pipeline
│   └── genai/               # GenAI: Clinical chatbot + Prompt engineering/optimization
│       ├── chatbot.py       # Case-grounded chatbot (safety, intent routing, memory)
│       ├── prompt_registry.py   # Versioned prompt strategies (zero/few-shot, CoT, critique)
│       ├── prompt_optimizer.py  # Lint, compress, score, A/B evaluate, meta-prompt optimize
│       └── api.py           # FastAPI router (/api/v1/chat, /api/v1/prompts/*)
└── frontend/                # React + Vite + Tailwind CSS SPA
    ├── src/
    │   ├── store/           # Redux Toolkit config
    │   ├── components/      # DICOM Canvas Viewer & Causal SVG DAG Viewer
    │   ├── App.jsx          # Dashboard layout & routers
    │   └── main.jsx         # App bootstrapping
    └── tailwind.config.js   # Style custom parameters
```

---

## 🛠️ Installation Guide

### Prerequisites
- Node.js (v18+)
- Python (v3.10+)
- MongoDB (running locally or in a container)

### Step 1: Run Express Backend
1. Open a terminal and navigate to `./backend`
2. Configure `.env` if custom MongoDB URI or JWT secrets are desired (defaults are included in code).
3. Install dependencies and start server:
   ```bash
   cd backend
   npm install
   npm run dev
   ```
   *Server will boot on `http://localhost:5000`*

### Step 2: Run Python AI Backend
1. Open a terminal and navigate to `./ai_backend`
2. Initialize virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install packages and boot FastAPI:
   ```bash
   pip install -r requirements.txt
   python main.py
   ```
   *FastAPI server will boot on `http://localhost:8000`*

### Step 3: Run React Frontend
1. Open a terminal and navigate to `./frontend`
2. Install packages and start Vite dev server:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   *Dev server will host on `http://localhost:5173`*

---

## 🐳 Docker Deployment Guide

To deploy the entire production stack (MongoDB, Express API, FastAPI Engine) using containers:

1. Ensure Docker Desktop is running.
2. From the root directory, run:
   ```bash
   docker-compose up --build
   ```
3. Access the services:
   - Frontend app: Use local dev server proxying port 5000.
   - Backend Gateway: `http://localhost:5000`
   - AI Engine Docs: `http://localhost:8000/docs`

---

## 🧪 Verification & Testing Suite

We have created a dedicated python unit testing suite `verify_apis.py` to check the math behind causal adjustments and confirm LangGraph compiles successfully.

Run the test suite with:
```bash
python verify_apis.py
```

---

## 🤖 GenAI Features

### 1. Clinical AI Chatbot
A case-grounded assistant for clinicians (plus a plain-language mode for patient explanations), available in the sidebar as **AI Assistant** for Admin, Doctor and Radiologist roles.

| Capability | How it works |
|---|---|
| **Grounding (RAG-style)** | The selected case's patient data + AI diagnosis, differential, findings, treatment and causal what-if results are compacted into a *case brief* injected into the system prompt. The model is told to cite data points and never invent values. |
| **Intent routing** | Each message is classified (`explain_diagnosis`, `medication`, `what_if`, `investigations`, `patient_summary`, `general_medical`) and a task hint steers the answer. |
| **Safety guardrails** | Prompt-injection blocking, phone/e-mail/ID redaction before anything reaches the LLM, emergency red-flag banner, and a standing decision-support disclaimer. |
| **Conversation memory** | Per-session history windowed to a token budget; older turns are condensed. A different case starts a fresh session. |
| **Provider-agnostic** | Uses `get_llm_client()` - works with Ollama, OpenAI, Gemini and the fallback chain. |
| **Graceful degradation** | If the LLM is unreachable, a rule-based summary of the case is returned and labelled `RULE-BASED FALLBACK`. |
| **Audit + persistence** | Transcripts are stored in MongoDB (`ChatSession`) and every chat is written to the audit log. |

**Endpoints**
- Node: `POST /api/chat`, `GET /api/chat/sessions`, `GET|DELETE /api/chat/sessions/:sessionId`
- FastAPI: `POST /api/v1/chat`, `GET|DELETE /api/v1/chat/{session_id}`

### 2. Prompt Engineering / Optimization
Clinical-reasoning prompts are now versioned strategies in `ai_backend/genai/prompt_registry.py`:

| Version | Techniques | Notes |
|---|---|---|
| `v1_baseline` *(default)* | role, 10-step chain-of-thought, JSON schema, guardrails | The original prompt - behaviour unchanged |
| `v2_structured` | role, zero-shot, compact CoT, JSON schema, guardrails | Roughly half the tokens of v1 |
| `v3_fewshot_critique` | role, few-shot example, CoT, self-critique, schema, guardrails | Best grounding, more tokens |

Switch the production strategy with `PROMPT_VERSION` in `ai_backend/.env` (no code change). Every LLM result now reports the `prompt_version` it used.

The **Prompt Lab** (Admin sidebar) and `genai/prompt_optimizer.py` provide:
- **Lint** - static checks (role, schema, JSON-only, guardrails, citations, uncertainty, few-shot, reasoning steps, length) with a 0-100 score and fix tips.
- **Context compression** - fits the AI-findings block into a token budget by dropping low-value sections first (14-class table → quality indicators → top list); the primary prediction is never removed.
- **A/B evaluation** - runs each strategy over built-in test cases and scores JSON validity, schema completeness, differential quality, probability sanity and a hallucination/grounding check; ranks by `quality - 0.05 x (tokens/1000)`.
- **Auto-optimize (meta-prompting)** - asks the LLM to rewrite a prompt using the lint findings, rejects rewrites that drop evidence placeholders, and A/B-tests the rewrite against the original.
- **Dry-run mode** - a deterministic mock LLM so everything can be demonstrated and tested with no model server (dry-run output is synthetic, not clinical).

**Endpoints** (Admin only on Node): `GET /api/prompts`, `POST /api/prompts/{lint|compress|evaluate|optimize}` (FastAPI: `/api/v1/prompts/...`).

### Testing the GenAI layer
```bash
python verify_genai.py      # 49 offline checks - no GPU, Ollama or API keys needed
```

---

## 📖 API Documentation

### Node.js REST API
- `POST /api/auth/seed` - Generates test login credentials for Admin, Doctor, Radiologist, Lab Tech, Patient, and Receptionist.
- `POST /api/auth/login` - Authenticates user and returns JWT Token.
- `POST /api/patients` - Registers a new patient record (RBAC restricted to Receptionist/Doctor).
- `POST /api/reports/upload` - Receives medical file, forwards it to FastAPI AI server, and inserts compiled report in MongoDB.
- `POST /api/reports/:id/comment` - Approves/rejects/annotates AI predictions.
- `POST /api/chat` - Clinical AI chatbot message (optionally grounded on `caseId`).
- `GET /api/prompts`, `POST /api/prompts/evaluate|optimize|lint|compress` - Prompt engineering tools (Admin).

### FastAPI AI Engine
- `POST /api/v1/diagnose` - Runs file uploads through modality deep learning networks and LangGraph agent workflow.
- `POST /api/v1/causal/what-if` - Receives interventional symptom variables and outputs counterfactual disease probabilities.
- `POST /api/v1/chat` - Case-grounded clinical chatbot with session memory and safety guardrails.
- `GET /api/v1/prompts`, `POST /api/v1/prompts/lint|compress|evaluate|optimize` - Prompt registry, scoring and optimization.
