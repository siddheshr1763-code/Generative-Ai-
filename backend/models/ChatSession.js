const mongoose = require('mongoose');

// Persistent transcript of a Clinical AI Chatbot conversation (one per session)
const ChatMessageSchema = new mongoose.Schema({
  role: { type: String, enum: ['user', 'assistant'], required: true },
  content: { type: String, required: true },
  intent: { type: String, default: '' },
  source: { type: String, default: '' },          // llm | rule_based | guardrail
  createdAt: { type: Date, default: Date.now }
}, { _id: false });

const ChatSessionSchema = new mongoose.Schema({
  sessionId: { type: String, required: true, unique: true, index: true },
  user: { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
  clinicalCase: { type: mongoose.Schema.Types.ObjectId, ref: 'ClinicalCase' },
  audience: { type: String, enum: ['clinician', 'patient'], default: 'clinician' },
  messages: { type: [ChatMessageSchema], default: [] },
  createdAt: { type: Date, default: Date.now },
  updatedAt: { type: Date, default: Date.now }
});

module.exports = mongoose.model('ChatSession', ChatSessionSchema);
