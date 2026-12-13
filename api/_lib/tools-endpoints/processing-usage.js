'use strict';

const { createHmac, timingSafeEqual } = require('node:crypto');
const { readUsage: readDailyCounts } = require('../processing-usage');
const { sendJson } = require('../tools-api');

const PATH = '/api/tools/processing-usage';
const VERSION = 'home-usage-v1';
const CLOCK_SKEW = 60;
const MAX_NONCES = 1024;
const HEX_64 = /^[a-f0-9]{64}$/;

function sign(secret, ...fields) {
  // Both implementations use the 64 characters as the key, not decoded bytes.
  return createHmac('sha256', secret).update([VERSION, ...fields].join('\n'), 'utf8').digest('hex');
}

function isEmptyGet(req) {
  // Vercel adds the route parameter to req.query even on a query-free URL.
  const { headers, query = {}, body } = req;
  const slug = Array.isArray(query.slug) && query.slug.length === 1 ? query.slug[0] : query.slug;
  return req.url === PATH && Object.keys(query).every(key => key === 'slug') &&
    (slug === undefined || slug === 'processing-usage') &&
    headers['transfer-encoding'] === undefined &&
    (headers['content-length'] === undefined || headers['content-length'] === '0') &&
    (body == null || body === '' || (Buffer.isBuffer(body) && !body.length));
}

function createProcessingUsageHandler({ env = process.env, now = Date.now, readUsage = readDailyCounts } = {}) {
  // Per-instance replay protection. Even a request dated 60 seconds ahead
  // must expire before we forget its nonce. Only authenticated requests enter.
  const seen = new Map();
  return async (req, res) => {
    if (req.method !== 'GET') {
      res.setHeader('Allow', 'GET');
      return sendJson(res, 405, { ok: false });
    }
    const secret = env.PROCESSING_USAGE_FEED_SECRET;
    const time = req.headers['x-usage-time'];
    const nonce = req.headers['x-usage-nonce'];
    const signature = req.headers['x-usage-signature'];
    const seconds = Math.floor(now() / 1000);
    if (env.VERCEL_ENV !== 'production' || typeof secret !== 'string' || !HEX_64.test(secret) ||
        typeof time !== 'string' || !/^\d{10}$/.test(time) || Math.abs(seconds - Number(time)) > CLOCK_SKEW ||
        typeof nonce !== 'string' || !/^[a-f0-9]{32}$/.test(nonce) ||
        typeof signature !== 'string' || !HEX_64.test(signature) ||
        !timingSafeEqual(Buffer.from(signature), Buffer.from(sign(secret, 'GET', PATH, time, nonce)))) {
      return sendJson(res, 401, { ok: false });
    }
    if (!isEmptyGet(req)) return sendJson(res, 400, { ok: false });
    for (const [key, expiry] of seen) {
      if (expiry >= seconds) break;
      seen.delete(key);
    }
    if (seen.has(nonce)) return sendJson(res, 401, { ok: false });
    if (seen.size >= MAX_NONCES) seen.delete(seen.keys().next().value);
    seen.set(nonce, seconds + 2 * CLOCK_SKEW);

    let usage;
    try {
      usage = await readUsage();
    } catch { /* An unavailable query is never a valid report of no activity. */ }
    if (!usage) return sendJson(res, 503, { ok: false });

    const body = JSON.stringify(usage);
    res.statusCode = 200;
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Usage-Signature', sign(secret, '200', time, nonce, body));
    res.end(body);
  };
}

module.exports = createProcessingUsageHandler();
module.exports.createProcessingUsageHandler = createProcessingUsageHandler;
