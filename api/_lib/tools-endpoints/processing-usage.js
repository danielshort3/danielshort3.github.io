'use strict';

const { createHmac, timingSafeEqual } = require('node:crypto');
const { readUsage: readDailyCounts, readReport: readWindowsReport } = require('../processing-usage');
const { sendJson } = require('../tools-api');

const PATH = '/api/tools/processing-usage';
const CLOCK_SKEW = 60;
const MAX_NONCES = 1024;
const HEX_64 = /^[a-f0-9]{64}$/;

function sign(secret, ...fields) {
  // Both implementations use the 64 characters as the key, not decoded bytes.
  return createHmac('sha256', secret).update(fields.join('\n'), 'utf8').digest('hex');
}

function createProcessingUsageHandler({
  env = process.env, now = Date.now, readUsage = readDailyCounts, readReport = readWindowsReport
} = {}) {
  // Per-instance replay protection. Even a request dated 60 seconds ahead
  // must expire before we forget its nonce. Only authenticated requests enter.
  const seen = new Map();
  return async (req, res) => {
    if (req.method !== 'GET') {
      res.setHeader('Allow', 'GET');
      return sendJson(res, 405, { ok: false });
    }
    const secret = env.PROCESSING_USAGE_FEED_SECRET;
    const requested = req.headers['x-usage-version'];
    const version = requested === '2' ? 'home-usage-v2' : 'home-usage-v1';
    const time = req.headers['x-usage-time'];
    const nonce = req.headers['x-usage-nonce'];
    const signature = req.headers['x-usage-signature'];
    const seconds = Math.floor(now() / 1000);
    if ((requested !== undefined && requested !== '2') ||
        env.VERCEL_ENV !== 'production' || typeof secret !== 'string' || !HEX_64.test(secret) ||
        typeof time !== 'string' || !/^\d{10}$/.test(time) || Math.abs(seconds - Number(time)) > CLOCK_SKEW ||
        typeof nonce !== 'string' || !/^[a-f0-9]{32}$/.test(nonce) ||
        typeof signature !== 'string' || !HEX_64.test(signature) ||
        !timingSafeEqual(Buffer.from(signature), Buffer.from(sign(secret, version, 'GET', PATH, time, nonce)))) {
      return sendJson(res, 401, { ok: false });
    }
    // The Tools router already matched the single processing-usage segment.
    // Vercel may rewrite the URL, query and empty body before dispatch. Sign
    // the canonical route and never forward request data into the fixed read.
    for (const [key, expiry] of seen) {
      if (expiry >= seconds) break;
      seen.delete(key);
    }
    if (seen.has(nonce)) return sendJson(res, 401, { ok: false });
    if (seen.size >= MAX_NONCES) seen.delete(seen.keys().next().value);
    seen.set(nonce, seconds + 2 * CLOCK_SKEW);

    let usage;
    try {
      usage = requested === '2' ? await readReport() : await readUsage();
    } catch { /* An unavailable query is never a valid report of no activity. */ }
    if (!usage) return sendJson(res, 503, { ok: false });

    const body = JSON.stringify(usage);
    if (Buffer.byteLength(body) > 512 * 1024) return sendJson(res, 503, { ok: false });
    res.statusCode = 200;
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Usage-Signature', sign(secret, version, '200', time, nonce, body));
    res.end(body);
  };
}

module.exports = createProcessingUsageHandler();
module.exports.createProcessingUsageHandler = createProcessingUsageHandler;
