import { SseStreamParser } from './lib/sseParser';

const DEFAULT_BASE = 'http://127.0.0.1:8000';
const RAW_API = (import.meta.env.VITE_API_URL || `${DEFAULT_BASE}/api/v2`).trim().replace(/\/+$/, '');
const API_V2_URL = /\/api\/v2$/i.test(RAW_API)
  ? RAW_API
  : /\/api\/v1$/i.test(RAW_API)
    ? RAW_API.replace(/\/api\/v1$/i, '/api/v2')
    : `${RAW_API}/api/v2`;

function authHeaders(ownerToken, apiKey = '') {
  const headers = { 'Content-Type': 'application/json' };
  if (ownerToken) headers['X-Owner-Token'] = ownerToken;
  if (apiKey) headers['X-API-Key'] = apiKey;
  return headers;
}

export async function createServerSession() {
  const response = await fetch(`${API_V2_URL}/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
  });
  if (!response.ok) {
    throw new Error(`Cannot initialize session (HTTP ${response.status})`);
  }
  return response.json(); // { session_id, owner_token, revision, expires_at_utc }
}

export async function deleteServerSession(sessionId, ownerToken) {
  if (!sessionId || !ownerToken) return;
  try {
    await fetch(`${API_V2_URL}/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
      headers: authHeaders(ownerToken),
      credentials: 'include',
    });
  } catch {
    // best-effort cleanup
  }
}

export async function cancelServerTurn(turnId, ownerToken) {
  if (!turnId || !ownerToken) return null;
  try {
    const response = await fetch(`${API_V2_URL}/turns/${encodeURIComponent(turnId)}/cancel`, {
      method: 'POST',
      headers: authHeaders(ownerToken),
      credentials: 'include',
    });
    if (!response.ok) return null;
    return response.json();
  } catch {
    return null;
  }
}

/**
 * Streaming chat via /api/v2/chat/stream with strict SSE protocol validation.
 */
export async function sendChatMessageStream(
  message,
  {
    scope = 'auto',
    sessionId = null,
    ownerToken = null,
    expectedRevision = null,
    clientRequestId = null,
    mode = 'normal',
    apiKey = '',
    signal,
    onAccepted,
    onStage,
    onEvidence,
    onUnit,
    onDone,
    onCancelled,
    onError,
  } = {}
) {
  const payload = {
    message,
    scope,
    mode,
  };
  if (sessionId) payload.session_id = sessionId;
  if (clientRequestId) payload.client_request_id = clientRequestId;
  if (expectedRevision !== null && expectedRevision !== undefined) {
    payload.expected_revision = expectedRevision;
  }

  let reader = null;
  try {
    const response = await fetch(`${API_V2_URL}/chat/stream`, {
      method: 'POST',
      headers: authHeaders(ownerToken, apiKey),
      credentials: 'include',
      body: JSON.stringify(payload),
      signal,
    });

    if (!response.ok) {
      let detail = `Lỗi kết nối (HTTP ${response.status})`;
      try {
        const errBody = await response.json();
        if (errBody?.detail?.message) detail = errBody.detail.message;
        else if (typeof errBody?.detail === 'string') detail = errBody.detail;
      } catch {
        // fallback message
      }
      onError?.(detail, response.status);
      return;
    }

    if (!response.body) {
      onError?.('Trình duyệt không hỗ trợ đọc luồng dữ liệu.');
      return;
    }

    reader = response.body.getReader();
    const parser = new SseStreamParser({
      onEvent: ({ type, payload: ev }) => {
        if (type === 'accepted') onAccepted?.(ev);
        else if (type === 'stage') onStage?.(ev);
        else if (type === 'evidence') onEvidence?.(ev);
        else if (type === 'unit') onUnit?.(ev);
        else if (type === 'done') onDone?.(ev.response);
        else if (type === 'cancelled') onCancelled?.(ev);
        else if (type === 'error') onError?.(ev.message || 'Lỗi từ hệ thống');
      },
      onProtocolError: (err) => {
        onError?.(`Lỗi giao thức SSE (${err.code})`);
      },
    });

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.feedBytes(value);
    }
    parser.finish();
  } catch (error) {
    if (error?.name === 'AbortError') return;
    onError?.(error?.message || 'Lỗi kết nối');
  } finally {
    if (reader) {
      try { await reader.cancel(); } catch { /* ignore */ }
    }
  }
}

export async function sendFeedback({
  sessionId,
  ownerToken,
  messageId,
  rating,
  consentStoreNote = false,
  note = '',
}) {
  if (!sessionId || !ownerToken || !messageId) return false;
  try {
    const response = await fetch(`${API_V2_URL}/feedback`, {
      method: 'POST',
      headers: authHeaders(ownerToken),
      credentials: 'include',
      body: JSON.stringify({
        session_id: sessionId,
        message_id: messageId,
        rating,
        consent_store_note: Boolean(consentStoreNote),
        note: consentStoreNote ? String(note || '').slice(0, 300) : null,
      }),
    });
    return response.ok;
  } catch {
    return false;
  }
}
