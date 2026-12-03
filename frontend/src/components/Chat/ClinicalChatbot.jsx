import React, { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { Bot, Send, User, ShieldAlert, RotateCcw, Sparkles, Loader2, Stethoscope, HeartHandshake } from 'lucide-react';

/**
 * Clinical AI Chatbot
 * Case-grounded assistant. Talks to  POST {API_BASE}/chat  (Node) -> FastAPI /api/v1/chat.
 * Props: API_BASE, getAxiosConfig, cases, selectedCase, theme
 */

const STARTERS = [
  'Summarise this case for handover',
  'Explain the AI diagnosis and its confidence',
  'What investigations should be done next?',
  'Any medication cautions I should check?',
];

// Minimal safe markdown: **bold**, "- " bullets, line breaks (no HTML injection)
function RichText({ text }) {
  const renderInline = (line, key) =>
    line.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
      part.startsWith('**') && part.endsWith('**')
        ? <strong key={`${key}-${i}`} className="font-bold">{part.slice(2, -2)}</strong>
        : <React.Fragment key={`${key}-${i}`}>{part}</React.Fragment>
    );
  return (
    <div className="space-y-1.5 leading-relaxed">
      {String(text).split('\n').map((line, i) => {
        if (!line.trim()) return <div key={i} className="h-1" />;
        if (/^\s*[-•*]\s+/.test(line)) {
          return (
            <div key={i} className="flex gap-2 pl-1">
              <span className="text-cyan-400">•</span>
              <span>{renderInline(line.replace(/^\s*[-•*]\s+/, ''), i)}</span>
            </div>
          );
        }
        return <div key={i}>{renderInline(line, i)}</div>;
      })}
    </div>
  );
}

export default function ClinicalChatbot({ API_BASE, getAxiosConfig, cases = [], selectedCase, theme }) {
  const isLight = theme === 'light';
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [sessionId, setSessionId] = useState(null);
  const [caseId, setCaseId] = useState(selectedCase?._id || '');
  const [audience, setAudience] = useState('clinician');
  const [suggestions, setSuggestions] = useState(STARTERS);
  const [error, setError] = useState('');
  const endRef = useRef(null);

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, loading]);
  useEffect(() => { if (selectedCase?._id) setCaseId(selectedCase._id); }, [selectedCase]);

  const resetChat = async () => {
    if (sessionId) {
      axios.delete(`${API_BASE}/chat/sessions/${sessionId}`, getAxiosConfig()).catch(() => {});
    }
    setMessages([]); setSessionId(null); setSuggestions(STARTERS); setError('');
  };

  const changeCase = (id) => {
    setCaseId(id);
    // A different case must not inherit the previous case's memory
    resetChat();
  };

  const send = async (text) => {
    const msg = (text ?? input).trim();
    if (!msg || loading) return;
    setInput(''); setError('');
    setMessages(m => [...m, { role: 'user', content: msg }]);
    setLoading(true);
    try {
      const res = await axios.post(
        `${API_BASE}/chat`,
        { message: msg, sessionId, caseId: caseId || undefined, audience },
        { ...getAxiosConfig(), timeout: 190000 }
      );
      const d = res.data;
      setSessionId(d.session_id);
      setSuggestions(d.suggested_questions?.length ? d.suggested_questions : STARTERS);
      setMessages(m => [...m, {
        role: 'assistant', content: d.reply, intent: d.intent, source: d.source,
        emergency: d.safety?.emergency, model: d.model, latency: d.latency_ms,
      }]);
    } catch (e) {
      setError(e.response?.data?.message || 'Could not reach the AI assistant. Check that the AI backend is running.');
    } finally {
      setLoading(false);
    }
  };

  const panel = isLight ? 'bg-white border-slate-200 text-[#0f172a]' : 'glass-panel text-white';
  const sub = isLight ? 'text-slate-500' : 'text-slate-400';

  return (
    <div className="max-w-5xl mx-auto space-y-4 font-sans text-xs">
      {/* Header */}
      <div className={`${panel} border rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3`}>
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-[#2563eb] to-[#06b6d4] flex items-center justify-center">
            <Bot size={20} className="text-white" />
          </div>
          <div>
            <h2 className="text-base font-bold font-display">Clinical AI Assistant</h2>
            <p className={`${sub} text-[11px]`}>Case-grounded decision support · answers cite the case data</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={caseId}
            onChange={(e) => changeCase(e.target.value)}
            className="glass-input text-[11px] max-w-[260px]"
          >
            <option value="">No case (general medical questions)</option>
            {cases.map(c => (
              <option key={c._id} value={c._id}>{c.caseId} · {c.patient?.name || 'Patient'} · {c.modality}</option>
            ))}
          </select>

          <div className="flex rounded-lg overflow-hidden border border-slate-700">
            {[['clinician', Stethoscope, 'Clinician'], ['patient', HeartHandshake, 'Plain language']].map(([k, Icon, label]) => (
              <button
                key={k}
                onClick={() => setAudience(k)}
                className={`px-2.5 py-1.5 flex items-center gap-1.5 text-[10px] font-bold cursor-pointer transition ${
                  audience === k ? 'bg-[#2563eb] text-white' : isLight ? 'bg-slate-100 text-slate-600' : 'bg-slate-900 text-slate-400'
                }`}
              >
                <Icon size={12} /> {label}
              </button>
            ))}
          </div>

          <button onClick={resetChat} title="New conversation"
            className="p-2 rounded-lg border border-slate-700 text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer">
            <RotateCcw size={14} />
          </button>
        </div>
      </div>

      {/* Conversation */}
      <div className={`${panel} border rounded-2xl p-4 h-[52vh] overflow-y-auto space-y-4`}>
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-center gap-2">
            <Sparkles size={28} className="text-cyan-400" />
            <p className="font-bold text-sm font-display">Ask about {caseId ? 'this case' : 'any clinical topic'}</p>
            <p className={`${sub} max-w-sm`}>
              {caseId
                ? 'Explain the AI diagnosis, check medication cautions, plan next investigations or draft a handover.'
                : 'Pick a case above to ground answers in the patient\u2019s data, or ask a general medical question.'}
            </p>
          </div>
        )}

        {messages.map((m, i) => (
          <div key={i} className={`flex gap-3 ${m.role === 'user' ? 'flex-row-reverse' : ''}`}>
            <div className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${
              m.role === 'user' ? 'bg-slate-700' : 'bg-gradient-to-tr from-[#2563eb] to-[#06b6d4]'
            }`}>
              {m.role === 'user' ? <User size={14} className="text-white" /> : <Bot size={14} className="text-white" />}
            </div>
            <div className={`max-w-[80%] rounded-2xl px-4 py-3 ${
              m.role === 'user'
                ? 'bg-[#2563eb] text-white'
                : m.emergency
                  ? 'bg-rose-500/10 border border-rose-500/40'
                  : isLight ? 'bg-slate-100' : 'bg-[#061826]/70 border border-white/5'
            }`}>
              <RichText text={m.content} />
              {m.role === 'assistant' && (
                <div className="mt-2 flex flex-wrap gap-2 text-[9px] font-mono text-slate-500">
                  {m.source === 'rule_based' && <span className="text-amber-400">RULE-BASED FALLBACK</span>}
                  {m.source === 'guardrail' && <span className="text-rose-400">GUARDRAIL</span>}
                  {m.intent && <span>intent: {m.intent}</span>}
                  {m.model && m.model !== 'none' && <span>{m.model}</span>}
                  {m.latency ? <span>{(m.latency / 1000).toFixed(1)}s</span> : null}
                </div>
              )}
            </div>
          </div>
        ))}

        {loading && (
          <div className="flex gap-3 items-center text-slate-400">
            <Loader2 size={16} className="animate-spin text-cyan-400" /> Thinking…
          </div>
        )}
        <div ref={endRef} />
      </div>

      {error && <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300">{error}</div>}

      {/* Suggestions */}
      <div className="flex flex-wrap gap-2">
        {suggestions.map(s => (
          <button key={s} onClick={() => send(s)} disabled={loading}
            className={`px-3 py-1.5 rounded-full border text-[10px] font-semibold cursor-pointer transition disabled:opacity-40 ${
              isLight ? 'border-slate-300 text-slate-600 hover:bg-slate-100' : 'border-slate-700 text-slate-300 hover:bg-slate-800'
            }`}>
            {s}
          </button>
        ))}
      </div>

      {/* Input */}
      <div className="flex gap-2">
        <textarea
          rows={1}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } }}
          maxLength={4000}
          placeholder="Ask a clinical question… (Enter to send, Shift+Enter for a new line)"
          className="glass-input flex-1 resize-none text-xs"
        />
        <button onClick={() => send()} disabled={loading || !input.trim()}
          className="px-4 rounded-xl bg-gradient-to-r from-[#2563eb] to-[#06b6d4] text-white font-bold flex items-center gap-2 disabled:opacity-40 cursor-pointer">
          <Send size={14} /> Send
        </button>
      </div>

      <p className="flex items-center gap-1.5 text-[10px] text-slate-500">
        <ShieldAlert size={12} /> AI-generated decision support. Verify against the full clinical picture; final decisions rest with the treating physician.
      </p>
    </div>
  );
}
