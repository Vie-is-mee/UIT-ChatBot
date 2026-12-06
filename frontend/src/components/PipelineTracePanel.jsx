import { useState } from 'react';
import {
  buildLatencyWaterfall,
  formatDurationMs,
  formatModelBadge,
  summarizeClaimVerification,
} from '../lib/traceFormat';

const ROUTE_REASON_LABELS = {
  fast_high_conf_factoid: 'High-confidence factoid -> Fast Core',
  fast_live_web_fresh: 'Fresh official UIT web notice -> Fast Core',
  fast_single_doc_no_ce: 'Single-doc crisp retrieval -> Fast Core',
  primary_temporal_or_cohort: 'Temporal / cohort sensitive -> Primary 550B',
  primary_multi_turn_history: 'Multi-turn history -> Primary 550B',
  primary_uncertain_ce_logit: 'Uncertain rerank score -> Primary 550B',
  primary_close_multi_doc_margin: 'Close multi-doc margin -> Primary 550B',
  primary_clarification_risk: 'Clarification risk -> Primary 550B',
  primary_unrestored_unaccented: 'Unaccented query -> Primary 550B',
  cache_hit: 'Versioned stateless cache hit',
  default: 'Single-core default route',
};

export default function PipelineTracePanel({ provider, telemetry, claims, cacheStatus, pal }) {
  const [expanded, setExpanded] = useState(false);

  const badge = formatModelBadge(provider, telemetry);
  const ver = summarizeClaimVerification(claims);
  const timings = telemetry?.stage_timings_ms || null;
  const waterfall = buildLatencyWaterfall(timings);
  const totalMs = timings?.total_ms;
  const ttftMs = telemetry?.ttft_ms;
  const rerankMs = timings?.rerank_ms;

  const hasTraceDetails = Boolean(telemetry || ver.totalFacts > 0);
  if (!hasTraceDetails) return null;

  let verLabel = null;
  let verColor = '#94a3b8';
  if (ver.totalFacts > 0) {
    if (ver.nliSupported === ver.totalFacts) {
      verLabel = `Span + NLI Supported (${ver.nliSupported}/${ver.totalFacts})`;
      verColor = '#22c55e';
    } else if (ver.nliSupported > 0 || ver.nliPartial > 0) {
      verLabel = `Span (${ver.spanVerified}/${ver.totalFacts}) · NLI ${ver.nliSupported}S/${ver.nliPartial}P`;
      verColor = '#38bdf8';
    } else {
      verLabel = `Span-Verified (${ver.spanVerified}/${ver.totalFacts}) · NLI not_checked`;
      verColor = '#94a3b8';
    }
  }

  const routeNote =
    ROUTE_REASON_LABELS[telemetry?.route_reason] ||
    (telemetry?.route_reason ? String(telemetry.route_reason).slice(0, 48) : null);

  return (
    <div style={{ marginTop: 8 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
        <span style={{
          fontSize: 10.5, fontWeight: 600, padding: '2px 8px', borderRadius: 99,
          background: `${badge.color}18`, border: `1px solid ${badge.color}55`, color: pal.ink,
        }}>
          {badge.label}
        </span>

        {totalMs !== undefined && totalMs !== null && (
          <span style={{
            fontSize: 10.5, fontFamily: "'JetBrains Mono', monospace", padding: '2px 7px',
            borderRadius: 99, background: `${pal.accent}12`, border: `1px solid ${pal.accent}30`, color: pal.mute,
          }}>
            E2E {formatDurationMs(totalMs)}
          </span>
        )}

        {ttftMs !== undefined && ttftMs !== null && (
          <span style={{
            fontSize: 10.5, fontFamily: "'JetBrains Mono', monospace", padding: '2px 7px',
            borderRadius: 99, background: `${pal.accent}12`, border: `1px solid ${pal.accent}30`, color: pal.mute,
          }}>
            TTFT {formatDurationMs(ttftMs)}
          </span>
        )}

        {verLabel && (
          <span style={{
            fontSize: 10.5, padding: '2px 8px', borderRadius: 99,
            background: `${verColor}16`, border: `1px solid ${verColor}45`, color: pal.ink,
          }}>
            {verLabel}
          </span>
        )}

        {telemetry?.web_search_used && (
          <span style={{
            fontSize: 10, padding: '2px 7px', borderRadius: 99,
            background: '#06b6d420', border: '1px solid #06b6d460', color: pal.ink,
          }}>
            Live UIT Web ({telemetry.web_hits || 1})
          </span>
        )}

        {telemetry?.self_repair_applied && (
          <span style={{
            fontSize: 10, padding: '2px 7px', borderRadius: 99,
            background: '#fbbf2420', border: '1px solid #fbbf2460', color: pal.ink,
          }}>
            Self-Repaired
          </span>
        )}

        {telemetry?.nli_escalated && (
          <span style={{
            fontSize: 10, padding: '2px 7px', borderRadius: 99,
            background: '#f9731620', border: '1px solid #f9731660', color: pal.ink,
          }}>
            Escalated → 550B
          </span>
        )}

        {telemetry && (
          <button
            type="button"
            aria-expanded={expanded}
            onClick={() => setExpanded((v) => !v)}
            style={{
              fontSize: 10.5, padding: '2px 8px', borderRadius: 6, cursor: 'pointer',
              background: 'transparent', border: `1px solid ${pal.accent}35`,
              color: pal.accent, fontFamily: 'inherit', fontWeight: 600,
            }}>
            Pipeline Trace {expanded ? '▾' : '▸'}
          </button>
        )}
      </div>

      {expanded && telemetry && (
        <div style={{
          marginTop: 8, padding: '10px 12px', borderRadius: 10,
          background: pal.isDark ? `${pal.panel}cc` : '#f8fafc',
          border: `1px solid ${pal.accent}28`, fontSize: 11.5, color: pal.mute,
        }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
            <strong style={{ color: pal.ink, fontSize: 11, letterSpacing: '0.06em', textTransform: 'uppercase' }}>
              Latency Waterfall & Routing Telemetry
            </strong>
            <span style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 10.5 }}>
              cache:{cacheStatus || (telemetry.cache_hit ? 'hit' : 'bypass')} · packed:{telemetry.packed_evidence_count}
              {telemetry.dynamic_pruned ? ' (pruned)' : ''}
            </span>
          </div>

          {routeNote && (
            <div style={{ marginBottom: 8, fontSize: 11, color: pal.ink }}>
              Route: <span style={{ color: pal.accent }}>{routeNote}</span>
              {rerankMs > 0 && (
                <span style={{ marginLeft: 10, color: pal.mute, fontFamily: "'JetBrains Mono', monospace" }}>
                  (mMiniLMv2 rerank: {formatDurationMs(rerankMs)})
                </span>
              )}
            </div>
          )}

          {waterfall.length > 0 ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
              {waterfall.map((row) => (
                <div key={row.key} style={{ display: 'grid', gridTemplateColumns: '148px 1fr 64px', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontSize: 11, color: pal.ink, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {row.label}
                  </span>
                  <div style={{ height: 7, borderRadius: 99, background: `${pal.accent}18`, overflow: 'hidden' }}>
                    <div style={{ width: `${row.pct}%`, height: '100%', borderRadius: 99, background: row.color }} />
                  </div>
                  <span style={{ fontSize: 10.5, textAlign: 'right', fontFamily: "'JetBrains Mono', monospace", color: pal.mute }}>
                    {formatDurationMs(row.ms)}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <div style={{ fontSize: 11 }}>Phản hồi tức thì từ VersionedAnswerCache ({formatDurationMs(totalMs)}).</div>
          )}
        </div>
      )}
    </div>
  );
}
