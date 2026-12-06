import { useContext, useState, useRef, useEffect, useCallback } from 'react';
import { ChatModeContext } from '../context/chatModeCtx';
import { cancelServerTurn, sendChatMessageStream } from '../api';
import { TurnTracker } from '../lib/turnState';
import { formatDurationMs } from '../lib/traceFormat';
import Message from './Message';

const STAGE_LABELS = {
  planning: 'Phân tích câu hỏi, phạm vi & hiệu lực thời gian...',
  web_searching: 'Tra cứu thông báo mới trên cổng chính thức UIT (*.uit.edu.vn)...',
  retrieving: 'Truy xuất Hybrid (BM25 + TF-IDF + E5) & Rerank mMiniLMv2...',
  generating: 'Tổng hợp nhận định có trích dẫn [E01..En]...',
  verifying: 'Kiểm chứng cấu trúc span / mã / ngày / số liệu...',
  repairing: 'Tự sửa lỗi xác minh cấu trúc (Verifier-Guided Self-Repair)...',
  nli_verifying: 'Kiểm định suy diễn ngữ nghĩa độc lập (NLI Entailment)...',
  escalating_primary: 'Nâng cấp sang lõi chính Nemotron-550B...',
};

export default function ChatBox({ pal, brand, suggested, apiKey }) {
  const {
    mode, messages, addMessage, isLoading, setIsLoading,
    sessionId, ownerToken, ensureSession, updateRevision, startNewSession,
    pendingQuery, consumePendingQuery, askQuery, editFromMessage,
  } = useContext(ChatModeContext);

  const trackerRef = useRef(new TurnTracker());
  const ownerTokenRef = useRef(ownerToken);
  useEffect(() => {
    ownerTokenRef.current = ownerToken;
  }, [ownerToken]);
  const scrollRef = useRef(null);
  const [input, setInput] = useState('');
  const [stages, setStages] = useState([]);
  const [verifiedUnits, setVerifiedUnits] = useState([]);
  const [metaInfo, setMetaInfo] = useState({ mode: null, corpusVersion: null });

  const scrollToBottom = useCallback(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, []);

  useEffect(() => { scrollToBottom(); }, [messages, stages, verifiedUnits, scrollToBottom]);

  // Abort active request ONLY when switching mode or unmounting (NEVER when ownerToken initializes!)
  useEffect(() => {
    const tracker = trackerRef.current;
    return () => {
      const activeId = tracker.invalidate();
      if (activeId && ownerTokenRef.current) cancelServerTurn(activeId, ownerTokenRef.current);
    };
  }, [mode]);

  const handleStop = useCallback(async () => {
    const activeTurnId = trackerRef.current.invalidate();
    setStages([]);
    setVerifiedUnits([]);
    setIsLoading(false);
    if (activeTurnId && ownerToken) {
      await cancelServerTurn(activeTurnId, ownerToken);
    }
  }, [ownerToken, setIsLoading]);

  const handleEditMessage = (index, newText) => {
    if (!newText.trim()) return;
    if (isLoading) {
      handleStop();
    }
    editFromMessage(index);
    askQuery(newText);
  };

  const handleSend = async (q) => {
    const trimmed = (q || '').trim();
    if (!trimmed || isLoading) return;

    setInput('');
    addMessage({ role: 'user', text: trimmed });
    setIsLoading(true);
    setStages([]);
    setVerifiedUnits([]);

    const { gen, signal } = trackerRef.current.beginTurn();
    const sess = await ensureSession();
    if (!trackerRef.current.isCurrent(gen)) return;

    const clientRequestId = (globalThis.crypto?.randomUUID?.() || `req_${Date.now()}_${Math.random().toString(16).slice(2)}`);

    await sendChatMessageStream(trimmed, {
      scope: mode,
      sessionId: sess.sessionId,
      ownerToken: sess.ownerToken,
      expectedRevision: sess.revision,
      clientRequestId,
      apiKey,
      signal,
      onAccepted: (ev) => {
        if (!trackerRef.current.isCurrent(gen)) return;
        if (ev.turn_id) trackerRef.current.setTurnId(gen, ev.turn_id);
        setMetaInfo({ mode: ev.stream_mode || null, corpusVersion: ev.corpus_version || null });
      },
      onStage: (ev) => {
        if (!trackerRef.current.isCurrent(gen)) return;
        const label = STAGE_LABELS[ev.stage] || `Đang xử lý (${ev.stage})...`;
        const elapsedMs = typeof ev.elapsed_ms === 'number' ? ev.elapsed_ms : null;
        setStages((prev) => {
          const exists = prev.some((s) => s.stage === ev.stage);
          if (exists) {
            return prev.map((s) =>
              s.stage === ev.stage ? { ...s, done: ev.status === 'finished', elapsedMs: elapsedMs ?? s.elapsedMs } : s
            );
          }
          return [
            ...prev.map((s) => ({ ...s, done: true })),
            { stage: ev.stage, message: label, done: ev.status === 'finished', elapsedMs },
          ];
        });
      },
      onUnit: (ev) => {
        if (!trackerRef.current.isCurrent(gen)) return;
        setVerifiedUnits((prev) => [...prev, ev]);
      },
      onDone: (envelope) => {
        if (!trackerRef.current.canCommitTerminal(gen)) return;
        setStages([]);
        setVerifiedUnits([]);
        setIsLoading(false);
        if (typeof envelope?.session_revision === 'number') {
          updateRevision(envelope.session_revision);
        }
        setMetaInfo({
          mode: envelope?.provider?.mode || null,
          corpusVersion: envelope?.corpus_version || null,
        });
        addMessage({
          id: envelope?.turn_id || null,
          role: 'bot',
          text: envelope?.answer || '',
          status: envelope?.status || 'answered',
          claims: envelope?.claims || [],
          citations: envelope?.citations || [],
          warnings: envelope?.warnings || [],
          provider: envelope?.provider || null,
          telemetry: envelope?.telemetry || null,
          cacheStatus: envelope?.cache_status || null,
          asOfDate: envelope?.as_of_date || null,
          freshnessState: envelope?.freshness_state || null,
          suggestions: envelope?.suggestions || [],
          sessionId: sess.sessionId,
          ownerToken: sess.ownerToken,
        });
      },
      onCancelled: () => {
        if (!trackerRef.current.canCommitTerminal(gen)) return;
        setStages([]);
        setVerifiedUnits([]);
        setIsLoading(false);
      },
      onError: (msg) => {
        if (!trackerRef.current.canCommitTerminal(gen)) return;
        setStages([]);
        setVerifiedUnits([]);
        setIsLoading(false);
        addMessage({
          id: null,
          role: 'bot',
          status: 'error',
          text: msg || 'Hệ thống tạm thời gặp sự cố. Bạn vui lòng thử lại sau.',
          citations: [],
          suggestions: [],
        });
      },
    });
  };

  const handleNewChat = async () => {
    if (isLoading) await handleStop();
    await startNewSession();
  };

  const handlerRef = useRef(null);
  useEffect(() => {
    handlerRef.current = handleSend;
  });
  useEffect(() => {
    if (pendingQuery && !isLoading) {
      const q = pendingQuery.q;
      consumePendingQuery();
      handlerRef.current?.(q);
    }
  }, [pendingQuery, isLoading, consumePendingQuery]);

  const hasMessages = messages.length > 0;
  const previewText = verifiedUnits.map((u) => u.text).join('\n\n');

  return (
    <section style={{
      background: pal.isDark ? pal.panel : '#ffffff',
      borderRadius: 20,
      border: `1px solid ${pal.accent}${pal.isDark ? '30' : '22'}`,
      minHeight: 580, display: 'flex', flexDirection: 'column', overflow: 'hidden',
      boxShadow: pal.isDark
        ? `0 30px 80px -40px ${pal.accent}80`
        : '0 30px 80px -40px rgba(29,78,216,0.35)',
    }}>
      {/* Header */}
      <div style={{
        padding: '14px 22px', display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        borderBottom: `1px solid ${pal.accent}${pal.isDark ? '20' : '15'}`,
        background: pal.isDark ? 'transparent' : pal.soft + '60',
        flexShrink: 0, gap: 10, flexWrap: 'wrap',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{ width: 8, height: 8, borderRadius: '50%', background: pal.warm, boxShadow: `0 0 12px ${pal.warm}` }} />
          <div style={{ fontSize: 13, fontWeight: 600, color: pal.ink }}>{brand.botName}</div>
          {metaInfo.mode && (
            <div style={{ fontSize: 10.5, color: pal.mute, padding: '2px 8px', borderRadius: 99, background: `${pal.accent}15`, border: `1px solid ${pal.accent}30` }}>
              {metaInfo.mode}
            </div>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          {hasMessages && (
            <NewChatButton pal={pal} onClick={handleNewChat} disabled={false} />
          )}
          <div style={{ fontSize: 11, color: pal.mute, fontFamily: "'JetBrains Mono', monospace" }} title={metaInfo.corpusVersion || ''}>
            {metaInfo.corpusVersion ? `corpus:${metaInfo.corpusVersion.slice(0, 12)}` : brand.version}
          </div>
        </div>
      </div>

      {/* Messages */}
      <div ref={scrollRef}
        className="px-4 sm:px-7 pt-5 sm:pt-7 pb-2"
        style={{
          flex: 1, overflowY: 'auto', minWidth: 0,
          scrollbarWidth: 'thin', scrollbarColor: `${pal.accent}40 transparent`,
        }}>
        {!hasMessages && !isLoading && (
          <EmptyState pal={pal} mode={mode} suggested={suggested} onAsk={handleSend} />
        )}

        {messages.map((msg, i) => (
          <Message
            key={msg.id || i}
            index={i}
            msg={msg}
            pal={pal}
            brand={brand}
            onChip={handleSend}
            onEdit={handleEditMessage}
            canEdit={true}
            sessionId={sessionId}
            ownerToken={ownerToken}
          />
        ))}

        {isLoading && stages.length > 0 && (
          <ThinkingPanel stages={stages} pal={pal} brand={brand} />
        )}

        {isLoading && previewText.length > 0 && (
          <StreamingBubble text={previewText} pal={pal} brand={brand} />
        )}

        {isLoading && stages.length === 0 && previewText.length === 0 && (
          <InitialLoader pal={pal} />
        )}
      </div>

      {/* Input & Stop */}
      <div className="px-3 py-4 sm:p-[14px_18px_18px]" style={{ borderTop: `1px solid ${pal.accent}${pal.isDark ? '20' : '15'}`, flexShrink: 0 }}>
        <div style={{
          display: 'flex', alignItems: 'center', gap: 6,
          padding: '6px 6px 6px 16px', borderRadius: 14,
          background: pal.soft, border: `1px solid ${pal.accent}35`,
        }}>
          <input
            id="chat-question-input"
            name="chat-question-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSend(input)}
            placeholder={brand.placeholder}
            disabled={isLoading}
            maxLength={1000}
            style={{
              flex: 1, background: 'transparent', border: 'none', outline: 'none',
              color: pal.ink, fontSize: 14, padding: '10px 0', fontFamily: 'inherit',
              minWidth: 0, opacity: isLoading ? 0.5 : 1,
            }}
          />
          {isLoading ? (
            <button
              onClick={handleStop}
              aria-label="Dừng"
              title="Dừng yêu cầu đang chạy"
              className="shrink-0 flex items-center justify-center"
              style={{
                padding: '0 14px', height: 40, borderRadius: 10, border: 'none',
                background: '#ef4444', color: '#fff', cursor: 'pointer',
                fontSize: 12.5, fontWeight: 600, fontFamily: 'inherit',
              }}>
              Dừng
            </button>
          ) : (
            <button
              onClick={() => handleSend(input)}
              disabled={!input.trim()}
              aria-label="Gửi"
              title="Gửi"
              className="shrink-0 flex items-center justify-center"
              style={{
                width: 40, height: 40, borderRadius: 10, border: 'none',
                background: `linear-gradient(135deg, ${pal.accent}, ${pal.accent2})`,
                color: '#fff',
                cursor: input.trim() ? 'pointer' : 'not-allowed',
                opacity: input.trim() ? 1 : 0.5,
                boxShadow: `0 8px 24px -8px ${pal.accent}`,
                fontFamily: 'inherit', transition: 'opacity .15s',
              }}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="12" y1="19" x2="12" y2="5" />
                <polyline points="5 12 12 5 19 12" />
              </svg>
            </button>
          )}
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 8, fontSize: 11, color: pal.mute, gap: 8, flexWrap: 'wrap' }}>
          <div>Dự án nghiên cứu sinh viên độc lập (không đại diện chính thức UIT) · Không nhập MSSV/thông tin cá nhân</div>
          <div>{mode === 'uit' ? 'Scope: UIT' : 'Scope: Khoa CNPM'}</div>
        </div>
      </div>
    </section>
  );
}

function NewChatButton({ pal, onClick, disabled }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title="Bắt đầu cuộc trò chuyện mới"
      style={{
        display: 'flex', alignItems: 'center', gap: 6,
        padding: '5px 12px', borderRadius: 8, border: `1px solid ${pal.accent}40`,
        background: 'transparent', color: pal.mute, fontSize: 12,
        cursor: disabled ? 'not-allowed' : 'pointer', fontFamily: 'inherit',
      }}
    >
      Cuộc trò chuyện mới
    </button>
  );
}

function EmptyState({ pal, mode, suggested, onAsk }) {
  return (
    <div style={{ textAlign: 'center', padding: '16px 0', width: '100%' }}>
      <div style={{
        display: 'inline-block', padding: '6px 14px', borderRadius: 99,
        background: `${pal.warm}15`, border: `1px solid ${pal.warm}40`, color: pal.warm,
        fontSize: 11, letterSpacing: '0.2em', fontWeight: 700, marginBottom: 20,
      }}>UIT-RAG · EVIDENCE-GROUNDED</div>

      <div style={{ fontFamily: "'Fraunces', serif", fontSize: 22, lineHeight: 1.4, color: pal.ink, maxWidth: 520, margin: '0 auto 8px' }}>
        Hỏi đáp tiếng Việt có trích dẫn nguồn kiểm chứng ({mode === 'uit' ? 'UIT' : 'Khoa CNPM'}).
      </div>
      <div style={{ fontSize: 13, color: pal.mute, marginBottom: 24 }}>
        Mọi nhận định sự thật đều gắn mã nguồn [E01] kèm đoạn trích nguyên văn.
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full max-w-[560px] mx-auto text-left">
        {suggested.map((s, i) => (
          <button key={i} onClick={() => onAsk(s.q)} style={{
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            padding: '12px 20px', borderRadius: 99, background: pal.soft,
            border: `1px solid ${pal.accent}35`, color: pal.ink, fontSize: 13.5,
            cursor: 'pointer', textAlign: 'center', fontFamily: 'inherit', fontWeight: 500,
          }}>
            <div style={{ lineHeight: 1.35 }}>{s.label}</div>
          </button>
        ))}
      </div>
    </div>
  );
}

function InitialLoader({ pal }) {
  return (
    <div style={{ display: 'flex', gap: 12, marginBottom: 18, alignItems: 'center' }}>
      <div style={{
        padding: '10px 16px', borderRadius: 16,
        background: pal.panel, border: `1px solid ${pal.accent}25`,
        fontSize: 13, color: pal.mute, fontStyle: 'italic',
      }}>
        Đang kết nối phiên truy vấn...
      </div>
    </div>
  );
}

function ThinkingPanel({ stages, pal, brand }) {
  return (
    <div style={{ display: 'flex', gap: 12, marginBottom: 18, alignItems: 'flex-start' }}>
      <div style={{ minWidth: 0 }}>
        <div style={{ fontSize: 11, color: pal.mute, letterSpacing: '0.15em', textTransform: 'uppercase', marginBottom: 6, fontWeight: 600 }}>
          {brand.botName}
        </div>
        <div style={{
          padding: '12px 16px', borderRadius: '4px 14px 14px 14px',
          background: `linear-gradient(180deg, ${pal.soft}, ${pal.panel})`,
          border: `1px solid ${pal.accent}25`,
          display: 'flex', flexDirection: 'column', gap: 6,
        }}>
          {stages.map((s, i) => (
            <div key={s.stage + i} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, fontSize: 13, color: s.done ? pal.mute : pal.ink, opacity: s.done ? 0.7 : 1 }}>
              <span>{s.done ? '✓' : '•'} {s.message}</span>
              {s.elapsedMs !== null && s.elapsedMs !== undefined && (
                <span style={{ fontSize: 11, fontFamily: "'JetBrains Mono', monospace", color: pal.accent }}>
                  {formatDurationMs(s.elapsedMs)}
                </span>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function StreamingBubble({ text, pal, brand }) {
  return (
    <div style={{ display: 'flex', gap: 12, marginBottom: 18, alignItems: 'flex-start' }}>
      <div style={{ maxWidth: '82%', minWidth: 0 }}>
        <div style={{ fontSize: 11, color: pal.mute, letterSpacing: '0.15em', textTransform: 'uppercase', marginBottom: 6, fontWeight: 600 }}>
          {brand.botName} · Đã kiểm chứng từng phần
        </div>
        <div style={{
          padding: '16px 18px', borderRadius: '4px 16px 16px 16px',
          background: `linear-gradient(180deg, ${pal.soft}, ${pal.panel})`,
          border: `1px solid ${pal.accent}25`, color: pal.ink, fontSize: 14.5, lineHeight: 1.75,
          whiteSpace: 'pre-wrap', wordBreak: 'break-word',
        }}>
          {text}
        </div>
      </div>
    </div>
  );
}
