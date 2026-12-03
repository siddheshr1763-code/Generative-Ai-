import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { FlaskConical, Play, Wand2, Minimize2, CheckCircle2, Loader2, Trophy } from 'lucide-react';

/**
 * Prompt Lab (Admin) — Prompt Engineering & Optimization console.
 * Talks to {API_BASE}/prompts/*  (Node proxy) -> FastAPI /api/v1/prompts/*
 */

const pct = (x) => `${Math.round((x || 0) * 100)}%`;

export default function PromptLab({ API_BASE, getAxiosConfig, theme }) {
  const isLight = theme === 'light';
  const [strategies, setStrategies] = useState([]);
  const [active, setActive] = useState('');
  const [dryRun, setDryRun] = useState(true);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [lint, setLint] = useState({});
  const [evalRes, setEvalRes] = useState(null);
  const [optRes, setOptRes] = useState(null);
  const [compressIn, setCompressIn] = useState('');
  const [budget, setBudget] = useState(300);
  const [compressOut, setCompressOut] = useState(null);

  const call = async (key, fn) => {
    setBusy(key); setError('');
    try { await fn(); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setBusy(''); }
  };

  useEffect(() => {
    call('load', async () => {
      const r = await axios.get(`${API_BASE}/prompts`, getAxiosConfig());
      setStrategies(r.data.strategies); setActive(r.data.active_version);
    });
    // eslint-disable-next-line
  }, []);

  const runLint = (v) => call(`lint-${v}`, async () => {
    const r = await axios.post(`${API_BASE}/prompts/lint`, { version: v }, getAxiosConfig());
    setLint(l => ({ ...l, [v]: r.data }));
  });
  const runEval = () => call('eval', async () => {
    const r = await axios.post(`${API_BASE}/prompts/evaluate`, { dry_run: dryRun }, { ...getAxiosConfig(), timeout: 600000 });
    setEvalRes(r.data);
  });
  const runOpt = () => call('opt', async () => {
    const r = await axios.post(`${API_BASE}/prompts/optimize`, { base_version: 'v2_structured', rewrite: true, dry_run: dryRun }, { ...getAxiosConfig(), timeout: 600000 });
    setOptRes(r.data);
  });
  const runCompress = () => call('cmp', async () => {
    const r = await axios.post(`${API_BASE}/prompts/compress`, { text: compressIn, budget_tokens: Number(budget) }, getAxiosConfig());
    setCompressOut(r.data);
  });

  const panel = isLight ? 'bg-white border-slate-200 text-[#0f172a]' : 'glass-panel text-white';
  const sub = isLight ? 'text-slate-500' : 'text-slate-400';
  const btn = 'px-3 py-2 rounded-lg bg-gradient-to-r from-[#2563eb] to-[#06b6d4] text-white font-bold text-[11px] flex items-center gap-1.5 disabled:opacity-40 cursor-pointer';

  return (
    <div className="max-w-6xl mx-auto space-y-5 font-sans text-xs">
      <div className={`${panel} border rounded-2xl p-5 flex flex-wrap items-center justify-between gap-3`}>
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-purple-500 to-[#06b6d4] flex items-center justify-center">
            <FlaskConical size={20} className="text-white" />
          </div>
          <div>
            <h2 className="text-base font-bold font-display">Prompt Lab</h2>
            <p className={`${sub} text-[11px]`}>Prompt engineering &amp; optimization for clinical reasoning</p>
          </div>
        </div>
        <label className="flex items-center gap-2 cursor-pointer select-none">
          <input type="checkbox" checked={dryRun} onChange={(e) => setDryRun(e.target.checked)} className="accent-cyan-400 w-4 h-4" />
          <span className={sub}>Dry-run (offline mock LLM — no model calls)</span>
        </label>
      </div>

      {error && <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300">{error}</div>}

      {/* Strategies */}
      <div className={`${panel} border rounded-2xl p-5 space-y-3`}>
        <h3 className="font-bold font-display text-sm">Prompt strategies</h3>
        <p className={sub}>Active in production: <span className="font-mono text-cyan-400">{active || '…'}</span> (set with <span className="font-mono">PROMPT_VERSION</span> in ai_backend/.env)</p>
        <div className="grid md:grid-cols-3 gap-3">
          {strategies.map(s => (
            <div key={s.version} className={`rounded-xl border p-4 space-y-2 ${s.active ? 'border-cyan-500/60' : isLight ? 'border-slate-200' : 'border-slate-800'}`}>
              <div className="flex justify-between items-start gap-2">
                <div>
                  <div className="font-bold">{s.name}</div>
                  <div className="font-mono text-[10px] text-slate-500">{s.version}</div>
                </div>
                {s.active && <span className="px-2 py-0.5 rounded-md bg-cyan-500/15 text-cyan-300 text-[9px] font-bold">ACTIVE</span>}
              </div>
              <p className={sub}>{s.description}</p>
              <div className="flex flex-wrap gap-1">
                {s.techniques.map(t => <span key={t} className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 text-[9px] font-mono">{t}</span>)}
              </div>
              <button onClick={() => runLint(s.version)} disabled={busy === `lint-${s.version}`} className="text-cyan-400 font-bold text-[10px] cursor-pointer hover:underline">
                {busy === `lint-${s.version}` ? 'Linting…' : 'Lint prompt →'}
              </button>
              {lint[s.version] && (
                <div className="pt-2 border-t border-slate-800 space-y-1">
                  <div className="font-bold">Quality score: {lint[s.version].score}/100 · ~{lint[s.version].prompt_tokens_est} tokens</div>
                  {lint[s.version].tips.length === 0
                    ? <div className="text-emerald-400 flex items-center gap-1"><CheckCircle2 size={12} /> No issues found</div>
                    : lint[s.version].tips.map(t => <div key={t} className="text-amber-300">• {t}</div>)}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* A/B evaluation */}
      <div className={`${panel} border rounded-2xl p-5 space-y-3`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-bold font-display text-sm">A/B evaluation</h3>
            <p className={sub}>Runs every strategy on the built-in test cases and scores JSON validity, schema completeness, differential quality, probability sanity and grounding.</p>
          </div>
          <button onClick={runEval} disabled={!!busy} className={btn}>
            {busy === 'eval' ? <Loader2 size={12} className="animate-spin" /> : <Play size={12} />} Run evaluation
          </button>
        </div>
        {evalRes && (
          <div className="space-y-2">
            <div className={sub}>Provider: <span className="font-mono">{evalRes.provider}/{evalRes.model}</span> · {evalRes.cases} cases{evalRes.dry_run && ' · synthetic dry-run output'}</div>
            <table className="w-full text-left">
              <thead className="text-[10px] uppercase text-slate-500">
                <tr><th className="py-1">#</th><th>Version</th><th>Quality</th><th>JSON valid</th><th>Avg tokens</th><th>Latency</th><th>Composite</th></tr>
              </thead>
              <tbody>
                {evalRes.leaderboard.map((r, i) => (
                  <tr key={r.version} className="border-t border-slate-800">
                    <td className="py-2">{i === 0 ? <Trophy size={13} className="text-amber-400" /> : i + 1}</td>
                    <td className="font-mono">{r.version}</td>
                    <td>{pct(r.avg_quality)}</td>
                    <td>{pct(r.json_valid_rate)}</td>
                    <td>{r.avg_prompt_tokens}</td>
                    <td>{Math.round(r.avg_latency_ms)} ms</td>
                    <td className="font-bold text-cyan-400">{r.composite}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className={sub}>Composite = quality − 0.05 × (prompt tokens / 1000). Winner: <span className="font-mono text-emerald-400">{evalRes.winner}</span></p>
          </div>
        )}
      </div>

      {/* Optimize */}
      <div className={`${panel} border rounded-2xl p-5 space-y-3`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-bold font-display text-sm">Auto-optimize (meta-prompting)</h3>
            <p className={sub}>Lints the base prompt, asks the LLM to rewrite it, then A/B-tests the rewrite against the original. Needs a live LLM (dry-run skips the rewrite).</p>
          </div>
          <button onClick={runOpt} disabled={!!busy} className={btn}>
            {busy === 'opt' ? <Loader2 size={12} className="animate-spin" /> : <Wand2 size={12} />} Optimize v2_structured
          </button>
        </div>
        {optRes && (
          <div className="space-y-2">
            <div>Base prompt lint score: <b>{optRes.lint_of_base.score}/100</b></div>
            {optRes.lint_of_base.tips.map(t => <div key={t} className="text-amber-300">• {t}</div>)}
            {optRes.rewrite?.skipped && <div className="text-slate-400">{optRes.rewrite.skipped}</div>}
            {optRes.rewrite?.rejected && <div className="text-rose-300">Rewrite rejected: {optRes.rewrite.rejected}</div>}
            {optRes.rewrite?.error && <div className="text-rose-300">{optRes.rewrite.error}</div>}
            {optRes.rewrite?.comparison && (
              <div className="space-y-1">
                <div className="font-bold">Rewrite {optRes.rewrite.version} vs original</div>
                {optRes.rewrite.comparison.map(r => (
                  <div key={r.version} className="font-mono">{r.version}: quality {pct(r.avg_quality)}, {r.avg_prompt_tokens} tokens, composite {r.composite}</div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Compression */}
      <div className={`${panel} border rounded-2xl p-5 space-y-3`}>
        <h3 className="font-bold font-display text-sm flex items-center gap-2"><Minimize2 size={14} /> Context compression</h3>
        <p className={sub}>Paste a formatted AI-findings block; low-value sections (14-class table, quality indicators) are dropped first to fit the token budget.</p>
        <textarea value={compressIn} onChange={(e) => setCompressIn(e.target.value)} rows={5}
          placeholder="Paste findings text here…" className="glass-input w-full text-[11px] font-mono" />
        <div className="flex items-center gap-3">
          <label className={sub}>Token budget</label>
          <input type="number" min={50} max={8000} value={budget} onChange={(e) => setBudget(e.target.value)} className="glass-input w-24 text-[11px]" />
          <button onClick={runCompress} disabled={!compressIn.trim() || !!busy} className={btn}>Compress</button>
        </div>
        {compressOut && (
          <div className="space-y-1">
            <div>{compressOut.original_tokens} → <b className="text-emerald-400">{compressOut.final_tokens}</b> tokens · removed: {compressOut.removed.join(', ') || 'nothing (already within budget)'}</div>
            <pre className="p-3 rounded-lg bg-black/30 text-[10px] whitespace-pre-wrap max-h-48 overflow-auto">{compressOut.text}</pre>
          </div>
        )}
      </div>
    </div>
  );
}
