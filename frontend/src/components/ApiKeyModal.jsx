import { useState, useEffect } from 'react';

/**
 * Optional BYOK modal with honest disclosure (fixes F18):
 * - Clearly explains no API key is required for the offline extractive_demo mode.
 * - Honestly discloses that an optional key is transmitted via X-API-Key header to the backend
 *   for the active turn only, kept strictly in React memory (not sessionStorage/localStorage).
 */
export default function ApiKeyModal({ pal, open, onSave, savedKey = '' }) {
  if (!open) return null;
  return <ApiKeyModalDialog pal={pal} onSave={onSave} initialKey={savedKey || ''} />;
}

function ApiKeyModalDialog({ pal, onSave, initialKey }) {
  const [key, setKey] = useState(initialKey);
  const [showKey, setShowKey] = useState(false);

  useEffect(() => {
    document.body.style.overflow = 'hidden';
    return () => { document.body.style.overflow = ''; };
  }, []);

  const overlayBg = pal.isDark ? 'rgba(4,10,30,0.78)' : 'rgba(10,26,58,0.50)';
  const cardBg = pal.isDark ? pal.panel : '#ffffff';

  return (
    <div style={{
      position: 'fixed', inset: 0, zIndex: 9999,
      background: overlayBg, backdropFilter: 'blur(8px)',
      display: 'grid', placeItems: 'center', padding: 24, overflowY: 'auto',
    }}>
      <div className="w-full sm:w-[min(640px,100%)] relative m-auto" style={{
        background: cardBg, borderRadius: 20, border: `1px solid ${pal.accent}30`, overflow: 'hidden',
      }}>
        <div style={{ padding: '22px 26px', borderBottom: `1px solid ${pal.accent}25` }}>
          <div style={{ fontSize: 11, color: pal.warm, letterSpacing: '0.18em', fontWeight: 700 }}>
            UIT-CHATBOT V2 · DỰ ÁN NGHIÊN CỨU SINH VIÊN ĐỘC LẬP
          </div>
          <div style={{ fontFamily: "'Fraunces', serif", fontSize: 22, color: pal.ink, marginTop: 6 }}>
            Chọn chế độ hoạt động
          </div>
          <p style={{ fontSize: 13.5, color: pal.mute, marginTop: 8, lineHeight: 1.55 }}>
            Bạn có thể chạy ngay ở chế độ <strong>Extractive Demo (không cần API key)</strong> với nguồn trích dẫn kiểm chứng.
            Chỉ nhập API key nếu bạn muốn dùng chế độ sinh câu trả lời từ nhà cung cấp cấu hình ở backend.
          </p>
        </div>

        <div style={{ padding: '18px 26px' }}>
          <label style={{ fontSize: 11, color: pal.mute, letterSpacing: '0.14em', fontWeight: 600, textTransform: 'uppercase' }}>
            API Key tuỳ chọn (không bắt buộc)
          </label>
          <div style={{
            marginTop: 8, display: 'flex', alignItems: 'center', gap: 8,
            padding: '4px 4px 4px 14px', borderRadius: 12,
            background: pal.soft, border: `1px solid ${pal.accent}40`,
          }}>
            <input
              type={showKey ? 'text' : 'password'}
              value={key}
              onChange={(e) => setKey(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && onSave(key.trim())}
              placeholder="Để trống để chạy chế độ không cần key"
              style={{
                flex: 1, background: 'transparent', border: 'none', outline: 'none',
                color: pal.ink, fontSize: 13.5, padding: '10px 0',
                fontFamily: "'JetBrains Mono', monospace", minWidth: 0,
              }}
            />
            <button onClick={() => setShowKey((s) => !s)} style={{
              padding: '8px 12px', borderRadius: 8, border: `1px solid ${pal.accent}30`,
              background: 'transparent', color: pal.mute, fontSize: 12, cursor: 'pointer',
            }}>
              {showKey ? 'Ẩn' : 'Hiện'}
            </button>
          </div>

          <div style={{
            marginTop: 14, padding: '10px 14px', borderRadius: 10,
            background: `${pal.warm}12`, border: `1px solid ${pal.warm}35`,
            fontSize: 12.5, color: pal.ink, lineHeight: 1.55,
          }}>
            <strong>Minh bạch bảo mật:</strong> Nếu bạn nhập API key, key chỉ được giữ trong bộ nhớ RAM của tab hiện tại (không lưu vào localStorage/sessionStorage) và được gửi qua header <code>X-API-Key</code> tới backend chỉ cho lượt hỏi đó, không lưu log hay lưu cơ sở dữ liệu.
          </div>
        </div>

        <div style={{ padding: '16px 26px', borderTop: `1px solid ${pal.accent}20`, display: 'flex', justifyContent: 'flex-end', gap: 10, flexWrap: 'wrap' }}>
          <button onClick={() => onSave('')} style={{
            padding: '10px 18px', borderRadius: 10, border: `1px solid ${pal.accent}40`,
            background: 'transparent', color: pal.ink, fontSize: 13, cursor: 'pointer',
          }}>
            Dùng chế độ không cần key
          </button>
          {key.trim() && (
            <button onClick={() => onSave(key.trim())} style={{
              padding: '10px 22px', borderRadius: 10, border: 'none',
              background: `linear-gradient(135deg, ${pal.accent}, ${pal.accent2})`,
              color: '#fff', fontSize: 13.5, fontWeight: 600, cursor: 'pointer',
            }}>
              Dùng key trong phiên này →
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
