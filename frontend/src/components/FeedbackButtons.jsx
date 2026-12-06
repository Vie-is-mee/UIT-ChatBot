import { useState } from 'react';
import { sendFeedback } from '../api';

export default function FeedbackButtons({ messageId, sessionId, ownerToken, accentColor }) {
  const [feedback, setFeedback] = useState(null);
  const [showInput, setShowInput] = useState(false);
  const [note, setNote] = useState('');
  const [consentNote, setConsentNote] = useState(false);
  const [submitted, setSubmitted] = useState(false);

  const handleLike = async () => {
    if (submitted) return;
    setFeedback('like');
    setSubmitted(true);
    await sendFeedback({ sessionId, ownerToken, messageId, rating: 'like', consentStoreNote: false });
  };

  const handleDislikeClick = () => {
    if (submitted) return;
    setFeedback('dislike');
    setShowInput(true);
  };

  const submitDislikeNote = async () => {
    setShowInput(false);
    setSubmitted(true);
    await sendFeedback({
      sessionId,
      ownerToken,
      messageId,
      rating: 'dislike',
      consentStoreNote: consentNote,
      note: consentNote ? note : '',
    });
  };

  if (submitted && !showInput) {
    return (
      <div style={{ fontSize: 12, color: '#9ca3af', marginTop: 8, marginLeft: 2, fontStyle: 'italic' }}>
        Cảm ơn bạn đã đánh giá! (Chỉ lưu xếp hạng ẩn danh; không lưu câu hỏi/trả lời gốc.)
      </div>
    );
  }

  return (
    <div style={{ marginTop: 8, marginLeft: 2 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <button onClick={handleLike} style={{
          background: 'transparent', border: `1px solid ${feedback === 'like' ? accentColor : '#9ca3af'}60`,
          cursor: 'pointer', color: feedback === 'like' ? accentColor : '#9ca3af',
          padding: '3px 10px', borderRadius: 6, fontSize: 12, fontFamily: 'inherit',
        }}>Hữu ích</button>
        <button onClick={handleDislikeClick} style={{
          background: 'transparent', border: `1px solid ${feedback === 'dislike' ? '#ef4444' : '#9ca3af'}60`,
          cursor: 'pointer', color: feedback === 'dislike' ? '#ef4444' : '#9ca3af',
          padding: '3px 10px', borderRadius: 6, fontSize: 12, fontFamily: 'inherit',
        }}>Chưa đúng</button>
      </div>

      {showInput && (
        <div style={{ marginTop: 10, padding: '8px 10px', borderRadius: 10, border: '1px solid #fecaca', maxWidth: 400 }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11.5, color: '#9ca3af', marginBottom: 6 }}>
            <input type="checkbox" checked={consentNote} onChange={(e) => setConsentNote(e.target.checked)} />
            Tôi đồng ý gửi ghi chú ngắn (được ẩn danh, tối đa 300 ký tự)
          </label>
          {consentNote && (
            <input
              type="text"
              maxLength={300}
              placeholder="Ghi chú ngắn (không nhập thông tin cá nhân)..."
              value={note}
              onChange={(e) => setNote(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && submitDislikeNote()}
              style={{ width: '100%', padding: '5px 8px', borderRadius: 6, border: '1px solid #475569', background: 'transparent', color: 'inherit', fontSize: 12.5, marginBottom: 6 }}
            />
          )}
          <button onClick={submitDislikeNote} style={{
            padding: '5px 12px', borderRadius: 8, border: 'none',
            background: '#f87171', color: '#fff', cursor: 'pointer', fontSize: 12, fontWeight: 600,
          }}>Gửi đánh giá</button>
        </div>
      )}
    </div>
  );
}
