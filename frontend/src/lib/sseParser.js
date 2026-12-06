/**
 * Spec-compliant SSE frame parser across arbitrary TCP/UTF-8 chunk boundaries (fixes F14).
 *
 * Guarantees:
 * - Decodes streaming UTF-8 bytes without splitting Vietnamese diacritics (`TextDecoder({stream:true})` + EOF flush).
 * - Handles CRLF (`\r\n`), LF (`\n`), multi-line `data:` frames, and `: heartbeat` comments.
 * - Enforces strictly increasing `seq` and consistent `turn_id`.
 * - Rejects malformed JSON instead of silently swallowing protocol errors.
 * - Enforces EXACTLY ONE terminal event (`done` | `error` | `cancelled`) before EOF.
 */

const TERMINAL_TYPES = new Set(['done', 'error', 'cancelled']);

export class SseStreamParser {
  constructor({ onEvent, onProtocolError } = {}) {
    this.onEvent = onEvent;
    this.onProtocolError = onProtocolError;
    this._decoder = new TextDecoder('utf-8');
    this._buffer = '';
    this._lastSeq = 0;
    this._turnId = null;
    this._terminalCount = 0;
    this._failed = false;
  }

  feedBytes(uint8Chunk) {
    if (this._failed) return;
    this._buffer += this._decoder.decode(uint8Chunk, { stream: true });
    this._drainFrames();
  }

  feedText(textChunk) {
    if (this._failed) return;
    this._buffer += textChunk;
    this._drainFrames();
  }

  finish() {
    if (this._failed) return false;
    // Flush trailing buffered UTF-8 bytes & final frame
    this._buffer += this._decoder.decode();
    if (this._buffer.trim().length > 0) {
      this._buffer += '\n\n';
      this._drainFrames();
    }
    if (!this._failed && this._terminalCount === 0) {
      this._fail('stream_eof_without_terminal');
      return false;
    }
    return !this._failed;
  }

  _fail(reason, detail = '') {
    if (this._failed) return;
    this._failed = true;
    this.onProtocolError?.({ code: reason, detail });
  }

  _drainFrames() {
    // Normalize CRLF -> LF on incoming buffer safely
    const normalized = this._buffer.replace(/\r\n/g, '\n');
    const parts = normalized.split('\n\n');
    this._buffer = parts.pop() ?? '';

    for (const rawFrame of parts) {
      if (this._failed) return;
      this._processFrame(rawFrame);
    }
  }

  _processFrame(rawFrame) {
    if (!rawFrame.trim()) return;

    let eventName = null;
    let idField = null;
    const dataLines = [];

    for (const line of rawFrame.split('\n')) {
      if (line.startsWith(':')) {
        // SSE comment / heartbeat — ignore safely
        continue;
      }
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('id:')) {
        idField = line.slice(3).trim();
      } else if (line.startsWith('data:')) {
        const val = line.slice(5);
        dataLines.push(val.startsWith(' ') ? val.slice(1) : val);
      }
    }

    if (dataLines.length === 0) return;

    const rawJson = dataLines.join('\n');
    let payload;
    try {
      payload = JSON.parse(rawJson);
    } catch (err) {
      this._fail('malformed_json', String(err?.message || 'parse error'));
      return;
    }

    if (!payload || typeof payload !== 'object') {
      this._fail('invalid_payload', 'SSE payload must be an object');
      return;
    }

    const type = payload.type || eventName;
    if (!type) {
      this._fail('missing_event_type');
      return;
    }

    // Sequence validation when seq/id present
    const seqNum = typeof payload.seq === 'number'
      ? payload.seq
      : (idField !== null && /^\d+$/.test(idField) ? Number(idField) : null);
    if (seqNum !== null) {
      if (!Number.isInteger(seqNum) || seqNum <= this._lastSeq) {
        this._fail('non_monotonic_seq', `got ${seqNum} after ${this._lastSeq}`);
        return;
      }
      this._lastSeq = seqNum;
    }

    // Track expected turn_id from accepted event
    if (type === 'accepted' && payload.turn_id) {
      this._turnId = payload.turn_id;
    } else if (this._turnId && payload.turn_id && payload.turn_id !== this._turnId) {
      this._fail('turn_id_mismatch', `expected ${this._turnId}, got ${payload.turn_id}`);
      return;
    }

    if (TERMINAL_TYPES.has(type)) {
      this._terminalCount += 1;
      if (this._terminalCount > 1) {
        this._fail('duplicate_terminal_event', type);
        return;
      }
    } else if (this._terminalCount > 0) {
      this._fail('event_after_terminal', type);
      return;
    }

    this.onEvent?.({ type, seq: seqNum, payload });
  }
}
