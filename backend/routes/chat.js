const express = require('express');
const router = express.Router();
const axios = require('axios');
const ChatSession = require('../models/ChatSession');
const ClinicalCase = require('../models/ClinicalCase');
const AIPrediction = require('../models/AIPrediction');
const AuditLog = require('../models/AuditLog');
const { protect, authorize } = require('../middleware/auth');

const aiUrl = () => process.env.AI_BACKEND_URL || 'http://127.0.0.1:8000';

// Roles allowed to use the clinical chatbot
const CLINICAL = ['Admin', 'Doctor', 'Radiologist'];

// Build the case context the FastAPI chatbot grounds its answers on
async function buildCaseContext(caseId) {
  const c = await ClinicalCase.findById(caseId).populate('patient');
  if (!c) return null;
  const pred = await AIPrediction.findOne({ clinicalCase: c._id }).sort({ createdAt: -1 });
  const p = c.patient ? c.patient.toObject() : {};
  return {
    patient: {
      name: p.name, age: p.age, gender: p.gender,
      symptoms: p.currentSymptoms || p.symptoms || c.chiefComplaint, history: p.medicalHistory,
      vitals: p.vitalSigns, allergies: p.allergies, medications: p.currentMedications
    },
    ai_prediction: pred ? pred.toObject() : {},
    doctor_notes: c.clinicalNotes || ''
  };
}

// @route   POST api/chat
// @desc    Send a message to the Clinical AI chatbot (optionally grounded on a case)
router.post('/', protect, authorize(...CLINICAL), async (req, res) => {
  try {
    const { message, sessionId, caseId, audience } = req.body;
    if (!message || !String(message).trim()) {
      return res.status(400).json({ success: false, message: 'Message is required' });
    }

    let caseContext;
    if (caseId) {
      caseContext = await buildCaseContext(caseId);
    }

    const ai = await axios.post(`${aiUrl()}/api/v1/chat`, {
      message: String(message).slice(0, 4000),
      session_id: sessionId || undefined,
      case_context: caseContext || undefined,
      audience: audience === 'patient' ? 'patient' : 'clinician'
    }, { timeout: 180000 });

    const d = ai.data;

    // Persist transcript (the user text stored is the redacted version the AI saw is not
    // returned, so store the original text only for the authenticated clinician's own session)
    await ChatSession.findOneAndUpdate(
      { sessionId: d.session_id },
      {
        $setOnInsert: { user: req.user._id, clinicalCase: caseId || undefined, audience: audience === 'patient' ? 'patient' : 'clinician' },
        $set: { updatedAt: new Date() },
        $push: {
          messages: {
            $each: [
              { role: 'user', content: String(message).slice(0, 4000) },
              { role: 'assistant', content: d.reply, intent: d.intent, source: d.source }
            ]
          }
        }
      },
      { upsert: true, new: true }
    );

    await AuditLog.create({
      user: req.user._id, userName: req.user.name, userRole: req.user.role,
      action: 'AI_CHAT', details: `intent=${d.intent} source=${d.source}${caseId ? ' case=' + caseId : ''}`,
      ipAddress: req.ip
    }).catch(() => {});

    res.json({ success: true, ...d });
  } catch (err) {
    const status = err.response?.status || 502;
    res.status(status).json({
      success: false,
      message: err.response?.data?.detail || 'AI chatbot service unavailable',
      error: err.message
    });
  }
});

// @route   GET api/chat/sessions
// @desc    List the current user's chat sessions
router.get('/sessions', protect, authorize(...CLINICAL), async (req, res) => {
  try {
    const sessions = await ChatSession.find({ user: req.user._id })
      .select('sessionId clinicalCase audience updatedAt messages')
      .sort({ updatedAt: -1 }).limit(30);
    res.json({
      success: true,
      sessions: sessions.map(s => ({
        sessionId: s.sessionId, clinicalCase: s.clinicalCase, audience: s.audience,
        updatedAt: s.updatedAt, messageCount: s.messages.length,
        preview: s.messages.find(m => m.role === 'user')?.content?.slice(0, 80) || ''
      }))
    });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   GET api/chat/sessions/:sessionId
router.get('/sessions/:sessionId', protect, authorize(...CLINICAL), async (req, res) => {
  try {
    const s = await ChatSession.findOne({ sessionId: req.params.sessionId, user: req.user._id });
    if (!s) return res.status(404).json({ success: false, message: 'Session not found' });
    res.json({ success: true, session: s });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

// @route   DELETE api/chat/sessions/:sessionId
router.delete('/sessions/:sessionId', protect, authorize(...CLINICAL), async (req, res) => {
  try {
    await ChatSession.deleteOne({ sessionId: req.params.sessionId, user: req.user._id });
    await axios.delete(`${aiUrl()}/api/v1/chat/${req.params.sessionId}`).catch(() => {});
    res.json({ success: true });
  } catch (err) {
    res.status(500).json({ success: false, message: err.message });
  }
});

module.exports = router;
