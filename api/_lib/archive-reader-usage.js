'use strict';

const { createHmac, randomBytes, timingSafeEqual } = require('node:crypto');
const { withArchiveAdmin, send, REGION } = require('./archive-reader-cloud');
const { getSessionCookie, getSessionKeys } = require('./tools-auth-session');
const { readJson } = require('./tools-api');

const ORIGIN = 'https://www.danielshort.me';
const TTL_SECONDS = 180;
const AWS_REASONS = new Set(['offline', 'timeout', 'unavailable', 'circuit-open', 'aws-only', 'disabled']);

// A receipt cannot authorize any read. Bind it to the existing admin cookie and
// keep the token, cookie and credentials out of both counters and logs.
function signature(req, payload) {
  const cookie = getSessionCookie(req);
  if (!cookie) throw Error('No cookie session.');
  return createHmac('sha256', getSessionKeys()[0]).update('archive-search-usage/v1\n')
    .update(cookie).update('\n').update(payload).digest('hex');
}

function createReceipt(req, scope) {
  try {
    const payload = [scope, Math.floor(Date.now() / 1000), randomBytes(16).toString('hex')].join('.');
    return payload + '.' + signature(req, payload);
  } catch {
    // Optional metering must never block the read grant.
    return undefined;
  }
}

function createUsageHandler({ env = process.env, record = event => require('./processing-usage').recordUsage(event) } = {}) {
  const seen = new Map();
  return withArchiveAdmin(async (req, res) => {
    if (req.headers.origin !== ORIGIN || env.VERCEL_ENV !== 'production') {
      return send(req, res, 403, { ok: false });
    }
    if (!/^application\/json(?:\s*;\s*charset=utf-8)?$/i.test(req.headers['content-type'] || '')) {
      return send(req, res, 415, { ok: false });
    }
    let input;
    try {
      input = await readJson(req, { maxBytes: 384 });
    } catch (error) {
      return send(req, res, error.statusCode === 413 ? 413 : 400, { ok: false });
    }
    const { provider, reason, receipt } = input || {};
    if (!input || Object.keys(input).sort().join(',') !== 'provider,reason,receipt' ||
        !(provider === 'home' && reason === 'direct' || provider === 'aws' && AWS_REASONS.has(reason)) ||
        typeof receipt !== 'string' || !/^(both|home|aws)\.\d{10}\.[a-f0-9]{32}\.[a-f0-9]{64}$/.test(receipt)) {
      return send(req, res, 400, { ok: false });
    }
    const [scope, issued, eventId, mac] = receipt.split('.');
    const now = Math.floor(Date.now() / 1000);
    let valid = false;
    try {
      valid = timingSafeEqual(Buffer.from(mac), Buffer.from(signature(req, [scope, issued, eventId].join('.'))));
    } catch { /* Unable to verify this session. */ }
    if (!valid || (scope !== 'both' && scope !== provider) || now < Number(issued) - 5 ||
        now > Number(issued) + TTL_SECONDS) return send(req, res, 403, { ok: false });
    // Suppress local retries before awaiting storage. The shared recorder also
    // receives the same opaque ID on every instance, independent of provider.
    for (const [id, expiry] of seen) {
      if (expiry >= now && seen.size < 4096) break;
      seen.delete(id);
    }
    if (!seen.has(eventId)) {
      seen.set(eventId, now + TTL_SECONDS + 5);
      try {
        await record({ project: 'archive', provider, reason, eventId, ...(provider === 'aws' ? { region: REGION } : {}) });
      } catch { /* Never expose storage failures to the private reader. */ }
    }
    return send(req, res, 200, { ok: true });
  });
}

module.exports = { createReceipt, createUsageHandler, reportUsage: createUsageHandler() };
