/**
 * Strict URL scheme validation for citation links and Markdown rendering (fixes F14 XSS).
 */
const ALLOWED_SCHEMES = new Set(['https:', 'http:']);

function hasControlChar(text) {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code <= 0x1f || code === 0x7f) return true;
  }
  return false;
}

export function isSafeExternalUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return false;
  const trimmed = rawUrl.trim();
  if (!trimmed || hasControlChar(trimmed)) return false;
  if (trimmed.startsWith('//')) return false;
  try {
    const parsed = new URL(trimmed);
    if (!ALLOWED_SCHEMES.has(parsed.protocol.toLowerCase())) return false;
    if (parsed.username || parsed.password) return false;
    if (!parsed.hostname) return false;
    return true;
  } catch {
    return false;
  }
}

export function sanitizeCitationUrl(rawUrl) {
  return isSafeExternalUrl(rawUrl) ? rawUrl.trim() : null;
}
