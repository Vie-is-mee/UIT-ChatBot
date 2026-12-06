/**
 * Pure formatting and validation helpers for the Pipeline Trace & Verification UI (P3C).
 * Zero external dependencies; unit-tested directly under Node 22 (`node --test`).
 */

const STAGE_META = [
  { key: 'planning_ms', label: 'Query Planning', color: '#38bdf8' },
  { key: 'web_search_ms', label: 'Live UIT Web Search', color: '#06b6d4' },
  { key: 'retrieval_total_ms', label: 'Hybrid Retrieval + Rerank', color: '#818cf8' },
  { key: 'generation_ms', label: 'LLM Generation', color: '#34d399' },
  { key: 'repair_ms', label: 'Verifier Self-Repair', color: '#fbbf24' },
  { key: 'nli_ms', label: 'Auxiliary NLI Judge', color: '#c084fc' },
  { key: 'escalation_ms', label: 'Primary 550B Escalation', color: '#f97316' },
];

export function formatDurationMs(value) {
  const num = Number(value);
  if (!Number.isFinite(num) || num < 0) return '—';
  if (num < 10) return `${num.toFixed(1)} ms`;
  if (num < 1000) return `${Math.round(num)} ms`;
  return `${(num / 1000).toFixed(2)} s`;
}

export function formatModelBadge(provider, telemetry) {
  if (telemetry?.cache_hit || provider?.stream_mode === 'cache_hit') {
    return { label: 'Cache Hit', tier: 'cache', color: '#22c55e' };
  }
  const model = String(provider?.model || '').toLowerCase();
  const mode = String(provider?.mode || '').toLowerCase();
  if (mode === 'extractive_demo' || model.includes('extractive')) {
    return { label: 'Extractive Demo (No-Key)', tier: 'offline', color: '#94a3b8' };
  }
  if (model.includes('nemotron-3-ultra-550b')) {
    return { label: 'Primary · Nemotron-550B', tier: 'primary', color: '#60a5fa' };
  }
  if (model.includes('nemotron-3.5-super-vl')) {
    return { label: 'Fast · Super-VL', tier: 'fast', color: '#34d399' };
  }
  if (model.includes('nemotron-3.5-lightning')) {
    return { label: 'Fast · Lightning', tier: 'fast', color: '#34d399' };
  }
  const safeShort = (provider?.model || provider?.mode || 'RAG Core').slice(0, 32);
  return { label: safeShort, tier: telemetry?.route_tier || 'single', color: '#a78bfa' };
}

export function summarizeClaimVerification(claims) {
  const list = Array.isArray(claims) ? claims : [];
  const facts = list.filter((c) => c && c.kind === 'fact');
  let spanVerified = 0;
  let nliSupported = 0;
  let nliPartial = 0;
  let nliUnsupported = 0;
  let nliNotChecked = 0;

  for (const f of facts) {
    if (f.support_status === 'span_verified') spanVerified += 1;
    if (f.semantic_status === 'supported') nliSupported += 1;
    else if (f.semantic_status === 'partially_supported') nliPartial += 1;
    else if (f.semantic_status === 'unsupported') nliUnsupported += 1;
    else nliNotChecked += 1;
  }

  return {
    totalFacts: facts.length,
    spanVerified,
    nliSupported,
    nliPartial,
    nliUnsupported,
    nliNotChecked,
  };
}

export function buildLatencyWaterfall(stageTimingsMs) {
  if (!stageTimingsMs || typeof stageTimingsMs !== 'object') return [];
  const rawTotal = Number(stageTimingsMs.total_ms);
  const rows = [];
  let sumParts = 0;

  for (const meta of STAGE_META) {
    const val = Number(stageTimingsMs[meta.key]);
    if (!Number.isFinite(val) || val <= 0) continue;
    sumParts += val;
    rows.push({
      key: meta.key,
      label: meta.label,
      ms: val,
      color: meta.color,
    });
  }

  const denom = Number.isFinite(rawTotal) && rawTotal > 0 ? Math.max(rawTotal, sumParts) : sumParts;
  if (denom <= 0) return [];

  return rows.map((r) => ({
    ...r,
    pct: Math.max(3, Math.min(100, Math.round((r.ms / denom) * 100))),
  }));
}
