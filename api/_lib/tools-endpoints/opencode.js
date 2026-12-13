'use strict';

const { createHmac, randomBytes } = require('node:crypto');
const { isToolsAdminClaims } = require('../short-links');
const { sendJson } = require('../tools-api');
const { assertSameOriginRequest, authenticateToolsRequest } = require('../tools-auth-session');
const usage = require('../processing-usage');

const SITE = 'https://www.danielshort.me';
const GATEWAY = 'https://daniel-pc.tail9686c5.ts.net';

module.exports = async function launchOpenCode(req, res) {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return sendJson(res, 405, { ok: false, error: 'Method not allowed.' });
  }
  try {
    assertSameOriginRequest(req);
    if (req.headers.origin !== SITE) throw new Error('Invalid launch origin');
  } catch {
    return sendJson(res, 403, { ok: false, error: 'Open OpenCode from the website.' });
  }
  let claims;
  try {
    ({ claims } = await authenticateToolsRequest(req, { allowBearer: true }));
  } catch {
    return sendJson(res, 401, { ok: false, error: 'Sign in to open OpenCode.' });
  }
  if (!claims?.sub || !isToolsAdminClaims(claims)) {
    return sendJson(res, 403, { ok: false, error: 'Administrator access required.' });
  }
  const secret = process.env.OPENCODE_LAUNCH_SECRET || '';
  if (Buffer.byteLength(secret, 'utf8') < 32) {
    return sendJson(res, 503, { ok: false, error: 'OpenCode is unavailable.' });
  }
  const now = Math.floor(Date.now() / 1000);
  const jti = randomBytes(16).toString('base64url');
  const body = Buffer.from(JSON.stringify({
    v: 1, iss: SITE, aud: 'home-opencode', sub: claims.sub, origin: SITE,
    iat: now, exp: now + 60, jti
  })).toString('base64url');
  const signature = createHmac('sha256', secret).update(body, 'ascii').digest('base64url');
  // Only the PC sees redemption and any subsequent workspace activity.
  try {
    await usage.recordUsage({
      project: 'opencode', provider: 'home', reason: 'direct', eventId: jti
    });
  } catch { /* The signed launch remains valid if usage storage is unavailable. */ }
  return sendJson(res, 200, {
    ok: true,
    launchUrl: GATEWAY + '/opencode-launch',
    embedUrl: GATEWAY + '/opencode-embed',
    ticket: body + '.' + signature
  });
};
