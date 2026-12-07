import { useContext, useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkMath from 'remark-math';
import remarkGfm from 'remark-gfm';
import rehypeKatex from 'rehype-katex';
import FeedbackButtons from './FeedbackButtons';
import PipelineTracePanel from './PipelineTracePanel';
import { ChatModeContext } from '../context/chatModeCtx';
import { isSafeExternalUrl, sanitizeCitationUrl } from '../lib/urlSafety';

const STATUS_BADGES = {
  partial: { label: 'Trả lời một phần (đã lọc nhận định chưa đủ căn cứ)', color: '#f59e0b' },
  insufficient_evidence: { label: 'Chưa đủ bằng chứng trong nguồn hiện tại', color: '#94a3b8' },
  needs_clarification: { label: 'Cần làm rõ khóa/năm học', color: '#38bdf8' },
  conflicting_evidence: { label: 'Phát hiện nguồn cùng thẩm quyền mâu thuẫn', color: '#f97316' },
  error: { label: 'Lỗi xử lý', color: '#ef4444' },
};

const mdComponents = () => ({
  p: ({ children }) => <p style={{ margin: '0 0 8px', lineHeight: 1.75 }}>{children}</p>,
  ul: ({ children }) => <ul style={{ margin: '4px 0 8px', paddingLeft: 20 }}>{children}</ul>,
  ol: ({ children }) => <ol style={{ margin: '4px 0 8px', paddingLeft: 20 }}>{children}</ol>,
  li: ({ children }) => <li style={{ marginBottom: 4, lineHeight: 1.65 }}>{children}</li>,
  strong: ({ children }) => <strong style={{ fontWeight: 700 }}>{children}</strong>,
  em: ({ children }) => <em style={{ fontStyle: 'italic' }}>{children}</em>,
  // Security (F14): block untrusted URL schemes & disable remote images in Markdown
  a: ({ href, children }) => {
    if (!isSafeExternalUrl(href)) {
      return <span>{children}</span>;
    }
    return (
      <a href={href} target="_blank" rel="noopener noreferrer" style={{ textDecoration: 'underline' }}>
        {children}
      </a>
    );
  },
  img: () => null,
  table: ({ children }) => (
    <div style={{ overflowX: 'auto', maxWidth: '100%', margin: '8px 0', borderRadius: 8, border: '1px solid rgba(0,0,0,0.12)' }}>
      <table style={{ minWidth: '100%', borderCollapse: 'collapse', fontSize: 13.5 }}>{children}</table>
    </div>
  ),
  thead: ({ children }) => <thead style={{ background: 'rgba(0,0,0,0.06)' }}>{children}</thead>,
  tbody: ({ children }) => <tbody>{children}</tbody>,
  tr: ({ children }) => <tr style={{ borderBottom: '1px solid rgba(0,0,0,0.08)' }}>{children}</tr>,
  th: ({ children, style }) => <th style={{ padding: '8px 10px', textAlign: style?.textAlign || 'left', fontWeight: 700 }}>{children}</th>,
  td: ({ children, style }) => <td style={{ padding: '8px 10px', textAlign: style?.textAlign || 'left', verticalAlign: 'top' }}>{children}</td>,
});

export default function Message({ msg, pal, brand, onChip, onEdit, index, canEdit, sessionId, ownerToken }) {
  const { mode, switchMode } = useContext(ChatModeContext);
  const [copied, setCopied] = useState(false);
  const [openCiteId, setOpenCiteId] = useState(null);

  if (msg.role === 'user') {
    return <UserMessage msg={msg} pal={pal} index={index} onEdit={onEdit} canEdit={canEdit} />;
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText(msg.text || '');
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* ignore */ }
  };

  const citations = Array.isArray(msg.citations) ? msg.citations : [];
  const claims = Array.isArray(msg.claims) ? msg.claims : [];
  const statusMeta = STATUS_BADGES[msg.status] || null;
  const otherMode = mode === 'uit' ? 'cnpm' : 'uit';
  const otherLabel = mode === 'uit' ? 'Khám phá Khoa CNPM' : 'Xem toàn Trường UIT';

  return (
    <div style={{ display: 'flex', gap: 12, marginBottom: 18, alignItems: 'flex-start' }}>
      <div style={{
        flexShrink: 0, width: 36, height: 36, borderRadius: '50%',
        background: `conic-gradient(from 200deg, ${pal.accent}, ${pal.gold}, ${pal.accent2}, ${pal.accent})`,
        display: 'grid', placeItems: 'center', marginTop: 2, padding: 2,
      }}>
        <img src="/uit.jpg" alt="" style={{ width: '100%', height: '100%', borderRadius: '50%', objectFit: 'cover', background: pal.panel, padding: 2 }} />
      </div>

      <div style={{ maxWidth: '84%', minWidth: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 6, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{ fontSize: 11, color: pal.mute, letterSpacing: '0.15em', textTransform: 'uppercase', fontWeight: 600 }}>
              {brand.botName}
            </span>
            {msg.provider?.mode && (
              <span style={{ fontSize: 10, color: pal.mute, padding: '1px 6px', borderRadius: 4, border: `1px solid ${pal.accent}30` }}>
                {msg.provider.mode}
              </span>
            )}
          </div>
          <button
            onClick={handleCopy}
            title={copied ? 'Đã sao chép' : 'Sao chép câu trả lời'}
            aria-label="Sao chép câu trả lời"
            style={{
              padding: '3px 8px', borderRadius: 6, border: `1px solid ${pal.accent}30`,
              background: 'transparent', color: copied ? pal.accent : pal.mute,
              fontSize: 11, cursor: 'pointer', fontFamily: 'inherit',
            }}>
            {copied ? 'Đã chép' : 'Sao chép'}
          </button>
        </div>

        {statusMeta && (
          <div style={{
            marginBottom: 8, padding: '6px 10px', borderRadius: 8, fontSize: 12,
            background: `${statusMeta.color}18`, border: `1px solid ${statusMeta.color}55`,
            color: pal.ink, fontWeight: 500,
          }}>
            {statusMeta.label}
          </div>
        )}

        {msg.provider?.degraded && (
          <div role="status" style={{
            marginBottom: 8, padding: '6px 10px', borderRadius: 8, fontSize: 12,
            background: `${pal.gold}18`, border: `1px solid ${pal.gold}55`, color: pal.ink,
          }}>
            Các mô hình ngôn ngữ đang quá tải, nên đây là các câu trích nguyên văn từ nguồn chính thức (chế độ dự phòng). Bạn có thể hỏi lại sau ít phút để nhận câu trả lời tổng hợp.
          </div>
        )}

        <div style={{
          padding: '16px 18px', borderRadius: '4px 16px 16px 16px',
          background: `linear-gradient(180deg, ${pal.soft}, ${pal.panel})`,
          border: `1px solid ${pal.accent}25`,
          color: pal.ink, lineHeight: 1.75, fontSize: 14.5,
          fontFamily: "'Be Vietnam Pro', sans-serif",
        }}>
          <ReactMarkdown
            remarkPlugins={[remarkGfm, remarkMath]}
            rehypePlugins={[rehypeKatex]}
            components={mdComponents()}
          >
            {msg.text || ''}
          </ReactMarkdown>
        </div>

        {/* Interactive Pipeline Latency Waterfall & Routing Telemetry Panel (P3C) */}
        <PipelineTracePanel
          provider={msg.provider}
          telemetry={msg.telemetry}
          claims={claims}
          cacheStatus={msg.cacheStatus}
          pal={pal}
        />

        {/* Interactive Evidence Citation Drawer (T06 + P3C claim-level NLI badges) */}
        {citations.length > 0 && (
          <div style={{ marginTop: 10, padding: '10px 12px', borderRadius: 10, background: `${pal.accent}0a`, border: `1px solid ${pal.accent}25` }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <span style={{ fontSize: 10.5, color: pal.mute, fontWeight: 700, letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                Bằng chứng trích dẫn ({citations.length}) · span-verified
              </span>
              {msg.asOfDate && (
                <span style={{ fontSize: 10.5, color: pal.mute }}>as_of: {msg.asOfDate}</span>
              )}
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {citations.map((ev) => {
                const isOpen = openCiteId === ev.evidence_id;
                const safeUrl = sanitizeCitationUrl(ev.source_url);
                const linkedClaims = claims.filter(
                  (c) => c?.kind === 'fact' && Array.isArray(c.evidence_ids) && c.evidence_ids.includes(ev.evidence_id)
                );
                const hasNliSupported = linkedClaims.some((c) => c.semantic_status === 'supported');
                return (
                  <div key={ev.evidence_id} style={{ borderRadius: 8, border: `1px solid ${pal.accent}25`, background: pal.isDark ? `${pal.panel}aa` : '#ffffff', padding: '7px 10px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => setOpenCiteId(isOpen ? null : ev.evidence_id)}
                        style={{
                          background: 'transparent', border: 'none', color: pal.ink, cursor: 'pointer',
                          fontSize: 12, fontWeight: 600, padding: 0, textAlign: 'left', fontFamily: 'inherit',
                        }}>
                        [{ev.evidence_id}] {ev.title || ev.doc_id} {isOpen ? '▾' : '▸'}
                      </button>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                        {hasNliSupported && (
                          <span style={{
                            fontSize: 9.5, padding: '1px 6px', borderRadius: 99, fontWeight: 600,
                            background: '#22c55e18', border: '1px solid #22c55e55', color: pal.ink,
                          }}>
                            NLI Supported
                          </span>
                        )}
                        <span style={{ fontSize: 10, color: pal.mute }}>
                          {ev.source_kind} {ev.effective_from ? `· hiệu lực từ ${ev.effective_from}` : ''}
                        </span>
                      </div>
                    </div>
                    {isOpen && (
                      <div style={{ marginTop: 6, paddingTop: 6, borderTop: `1px dashed ${pal.accent}30`, fontSize: 12, color: pal.mute }}>
                        <blockquote style={{ margin: '0 0 6px', paddingLeft: 8, borderLeft: `2px solid ${pal.accent}`, color: pal.ink, fontStyle: 'italic' }}>
                          “{ev.quote}”
                        </blockquote>
                        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', fontSize: 11 }}>
                          <span>Trạng thái áp dụng: {ev.applicability}</span>
                          {safeUrl ? (
                            <a href={safeUrl} target="_blank" rel="noopener noreferrer" style={{ color: pal.accent2, textDecoration: 'underline' }}>
                              Mở nguồn gốc ↗
                            </a>
                          ) : (
                            <span>Nguồn nội bộ / không có URL công khai</span>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {msg.suggestions && msg.suggestions.length > 0 && (
          <div style={{ marginTop: 10, display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {msg.suggestions.map((c, i) => (
              <button key={i} onClick={() => onChip?.(c)} style={{
                padding: '6px 12px', borderRadius: 99, background: 'transparent',
                border: `1px solid ${pal.accent}50`, color: pal.accent, fontSize: 12, cursor: 'pointer', fontFamily: 'inherit',
              }}>{c}</button>
            ))}
            <button onClick={() => switchMode(otherMode)} style={{
              padding: '6px 12px', borderRadius: 99, background: 'transparent',
              border: `1px dashed ${pal.warm}80`, color: pal.warm, fontSize: 12, cursor: 'pointer', fontFamily: 'inherit',
            }}>{otherLabel}</button>
          </div>
        )}

        {msg.id && (msg.sessionId || sessionId) && (msg.ownerToken || ownerToken) && (
          <FeedbackButtons
            messageId={msg.id}
            sessionId={msg.sessionId || sessionId}
            ownerToken={msg.ownerToken || ownerToken}
            accentColor={pal.accent}
          />
        )}
      </div>
    </div>
  );
}

function UserMessage({ msg, pal, index, onEdit, canEdit }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(msg.text);
  const taRef = useRef(null);

  useEffect(() => {
    if (editing && taRef.current) taRef.current.focus();
  }, [editing]);

  const submit = () => {
    const next = draft.trim();
    if (!next) return;
    setEditing(false);
    onEdit?.(index, next);
  };

  if (editing) {
    return (
      <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 14 }}>
        <div style={{ width: '75%', maxWidth: 560, padding: 14, borderRadius: 14, background: pal.panel, border: `2px solid ${pal.accent}` }}>
          <textarea
            ref={taRef}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); }
              if (e.key === 'Escape') { setDraft(msg.text); setEditing(false); }
            }}
            rows={2}
            style={{ width: '100%', background: 'transparent', border: 'none', outline: 'none', color: pal.ink, fontSize: 14 }}
          />
          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 8 }}>
            <button onClick={() => { setDraft(msg.text); setEditing(false); }} style={{ padding: '6px 12px', background: 'transparent', border: 'none', color: pal.mute, cursor: 'pointer' }}>Huỷ</button>
            <button onClick={submit} style={{ padding: '6px 14px', borderRadius: 8, border: 'none', background: pal.accent, color: '#fff', cursor: 'pointer' }}>Cập nhật</button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', marginBottom: 14 }}>
      <div style={{
        maxWidth: '75%', padding: '11px 16px', borderRadius: '18px 18px 4px 18px',
        background: `linear-gradient(135deg, ${pal.accent}, ${pal.accent2})`,
        color: '#fff', fontSize: 14.5, lineHeight: 1.55, whiteSpace: 'pre-wrap', wordBreak: 'break-word',
      }}>
        {msg.text}
      </div>
      {canEdit && (
        <button onClick={() => setEditing(true)} style={{
          marginTop: 4, padding: '2px 8px', borderRadius: 6, border: `1px solid ${pal.accent}30`,
          background: 'transparent', color: pal.mute, fontSize: 11, cursor: 'pointer', fontFamily: 'inherit',
        }}>
          Chỉnh sửa
        </button>
      )}
    </div>
  );
}
