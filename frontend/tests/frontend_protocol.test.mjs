import test from 'node:test';
import assert from 'node:assert/strict';

import { SseStreamParser } from '../src/lib/sseParser.js';
import { isSafeExternalUrl, sanitizeCitationUrl } from '../src/lib/urlSafety.js';
import { TurnTracker } from '../src/lib/turnState.js';
import {
  buildLatencyWaterfall,
  formatDurationMs,
  formatModelBadge,
  summarizeClaimVerification,
} from '../src/lib/traceFormat.js';

test('URL sanitizer blocks XSS schemes and allows only safe http/https URLs', () => {
  assert.equal(isSafeExternalUrl('https://www.uit.edu.vn/gioi-thieu'), true);
  assert.equal(isSafeExternalUrl('http://daa.uit.edu.vn/quy-che'), true);
  assert.equal(isSafeExternalUrl('javascript:alert(1)'), false);
  assert.equal(isSafeExternalUrl('java\tscript:alert(1)'), false);
  assert.equal(isSafeExternalUrl('\u0001javascript:alert(1)'), false);
  assert.equal(isSafeExternalUrl('JAVASCRIPT:alert(1)'), false);
  assert.equal(isSafeExternalUrl('data:text/html,<script>alert(1)</script>'), false);
  assert.equal(isSafeExternalUrl('file:///etc/passwd'), false);
  assert.equal(isSafeExternalUrl('//evil.invalid/xss'), false);
  assert.equal(isSafeExternalUrl('https://user:pass@www.uit.edu.vn/'), false);
  assert.equal(sanitizeCitationUrl('javascript:void(0)'), null);
  assert.equal(sanitizeCitationUrl('https://se.uit.edu.vn/'), 'https://se.uit.edu.vn/');
});

test('SSE parser reassembles fragmented multi-byte Vietnamese UTF-8 and CRLF frames', () => {
  const events = [];
  const errors = [];
  const parser = new SseStreamParser({
    onEvent: (ev) => events.push(ev),
    onProtocolError: (err) => errors.push(err),
  });

  const wire = [
    ': heartbeat\r\n\r\n',
    'id: 1\r\nevent: accepted\r\ndata: {"type":"accepted","seq":1,"turn_id":"turn_1"}\r\n\r\n',
    'id: 2\r\nevent: unit\r\ndata: {"type":"unit","seq":2,"turn_id":"turn_1","text":"Trường Đại học Công nghệ Thông tin (ĐHQG-HCM)"}\r\n\r\n',
    'id: 3\r\nevent: done\r\ndata: {"type":"done","seq":3,"turn_id":"turn_1","response":{"status":"answered"}}\r\n\r\n',
  ].join('');

  const bytes = new TextEncoder().encode(wire);
  // Feed 3 bytes at a time — intentionally slices right through multi-byte Vietnamese characters!
  for (let i = 0; i < bytes.length; i += 3) {
    parser.feedBytes(bytes.slice(i, i + 3));
  }
  const ok = parser.finish();
  assert.equal(ok, true);
  assert.equal(errors.length, 0);
  assert.equal(events.length, 3);
  assert.equal(events[1].payload.text, 'Trường Đại học Công nghệ Thông tin (ĐHQG-HCM)');
  assert.equal(events[2].type, 'done');
});

test('SSE parser fails on malformed JSON, non-monotonic seq, duplicate terminal, and EOF without terminal', () => {
  // 1. Malformed JSON
  let err1 = null;
  const p1 = new SseStreamParser({ onProtocolError: (e) => { err1 = e; } });
  p1.feedText('id: 1\nevent: unit\ndata: {broken json\n\n');
  assert.equal(err1?.code, 'malformed_json');

  // 2. Non-monotonic sequence
  let err2 = null;
  const p2 = new SseStreamParser({ onProtocolError: (e) => { err2 = e; } });
  p2.feedText('id: 2\ndata: {"type":"stage","seq":2}\n\nid: 2\ndata: {"type":"done","seq":2}\n\n');
  assert.equal(err2?.code, 'non_monotonic_seq');

  // 3. Duplicate terminal event
  let err3 = null;
  const p3 = new SseStreamParser({ onProtocolError: (e) => { err3 = e; } });
  p3.feedText('id: 1\ndata: {"type":"done","seq":1}\n\nid: 2\ndata: {"type":"done","seq":2}\n\n');
  assert.equal(err3?.code, 'duplicate_terminal_event');

  // 4. EOF without terminal event
  let err4 = null;
  const p4 = new SseStreamParser({ onProtocolError: (e) => { err4 = e; } });
  p4.feedText('id: 1\ndata: {"type":"accepted","seq":1,"turn_id":"t1"}\n\n');
  assert.equal(p4.finish(), false);
  assert.equal(err4?.code, 'stream_eof_without_terminal');
});

test('TurnTracker rejects stale events after Stop/Edit/NewChat and prevents double terminal commit', () => {
  const tracker = new TurnTracker();
  const { gen: g1, signal: s1 } = tracker.beginTurn();
  assert.equal(tracker.setTurnId(g1, 'turn_A'), true);
  assert.equal(tracker.isCurrent(g1), true);

  // User presses Stop or Edit -> invalidates g1 and aborts signal
  const cancelledId = tracker.invalidate();
  assert.equal(cancelledId, 'turn_A');
  assert.equal(s1.aborted, true);
  assert.equal(tracker.isCurrent(g1), false);
  assert.equal(tracker.canCommitTerminal(g1), false);

  // New turn g2 commits terminal once and rejects duplicate commit
  const { gen: g2 } = tracker.beginTurn();
  assert.equal(tracker.canCommitTerminal(g2), true);
  assert.equal(tracker.canCommitTerminal(g2), false);
});

test('traceFormat formats durations safely, preserves honest NLI counts, and builds bounded waterfalls', () => {
  assert.equal(formatDurationMs(0.86), '0.9 ms');
  assert.equal(formatDurationMs(935.4), '935 ms');
  assert.equal(formatDurationMs(6087.8), '6.09 s');
  assert.equal(formatDurationMs(-5), '—');
  assert.equal(formatDurationMs(Number.NaN), '—');
  assert.equal(formatDurationMs(Number.POSITIVE_INFINITY), '—');

  assert.equal(
    formatModelBadge({ mode: 'cloud_llm', model: 'nvidia/nemotron-3.5-super-vl:free' }, { route_tier: 'fast' }).label,
    'Fast · Super-VL'
  );
  assert.equal(
    formatModelBadge({ mode: 'cloud_llm', model: 'nvidia/nemotron-3-ultra-550b-a55b:free' }, { cache_hit: true }).label,
    'Cache Hit'
  );

  const ver = summarizeClaimVerification([
    { kind: 'fact', support_status: 'span_verified', semantic_status: 'supported' },
    { kind: 'fact', support_status: 'span_verified', semantic_status: 'not_checked' },
    { kind: 'limitation', support_status: 'unverified', semantic_status: 'not_checked' },
  ]);
  assert.equal(ver.totalFacts, 2);
  assert.equal(ver.spanVerified, 2);
  assert.equal(ver.nliSupported, 1);
  assert.equal(ver.nliNotChecked, 1);

  const wf = buildLatencyWaterfall({
    planning_ms: 1.5,
    web_search_ms: 420,
    retrieval_total_ms: 1200,
    generation_ms: 2400,
    nli_ms: 900,
    total_ms: 4921.5,
    bad_nan: Number.NaN,
  });
  assert.equal(wf.length, 5);
  assert.equal(wf[1].key, 'web_search_ms');
  assert.ok(wf.every((r) => r.pct >= 3 && r.pct <= 100));
});
