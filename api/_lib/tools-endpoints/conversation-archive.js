'use strict';

const { readFile } = require('node:fs/promises');
const path = require('node:path');
const { isToolsAdminClaims } = require('../short-links');
const { assertSameOriginRequest, authenticateToolsRequest } = require('../tools-auth-session');
const { getArchiveFunctionOrigin } = require('../archive-reader-origin');
const { homeArchiveConfig, renderHomeReader } = require('../archive-reader-home');
const setPrivateArchiveHeaders = require('../archive-reader-headers');

const ASSETS = {
  page: path.join(__dirname, '../archive-reader/tool.html'),
  reader: path.join(__dirname, '../archive-reader/reader.html'),
  companion: path.join(__dirname, '../archive-reader/companion.zip'),
  access: path.join(__dirname, '../archive-reader/access.html')
};
const READER_POLICY = [
  "default-src 'none'", "script-src 'unsafe-inline'", "style-src 'unsafe-inline'",
  'font-src data:', 'img-src data: blob:', 'media-src blob:',
  'frame-src blob:', 'object-src blob:',
  "form-action 'none'", "base-uri 'none'", "frame-ancestors 'self'"
].join('; ');
const TOOL_POLICY = [
  "default-src 'none'", "script-src 'self'", "style-src 'self' 'unsafe-inline'",
  "font-src 'self'", "img-src 'self' data:", "connect-src 'self'", "frame-src 'self'",
  "form-action 'self'", "base-uri 'self'", "frame-ancestors 'none'"
].join('; ');
const ACCESS_POLICY = [
  "default-src 'none'", "script-src 'self'", "style-src 'self' 'unsafe-inline'",
  "font-src 'self'", "img-src 'self' data:", "connect-src 'self'",
  "form-action 'none'", "base-uri 'self'", "frame-ancestors 'none'"
].join('; ');

function send(req, res, status, mime, body) {
  res.statusCode = status;
  res.setHeader('Content-Type', mime);
  res.end(req.method === 'HEAD' ? undefined : body);
}

async function accessResponse(req, res, status, isPage, { reason, openTools = false } = {}) {
  const action = { 401: 'Sign in', 403: 'Switch account', 503: 'Try again' }[status];
  reason ??= status === 401 ? 'Sign in with your administrator account to open the archive.' : 'An administrator account is required to open the archive.';
  if (req.method === 'GET' && isPage && /text\/html/i.test(req.headers.accept || '')) {
    const template = await readFile(ASSETS.access, 'utf8');
    res.setHeader('Content-Security-Policy', ACCESS_POLICY);
    return send(req, res, status, 'text/html; charset=utf-8', template
      .replace('{{status}}', String(status))
      .replace('{{reason}}', reason)
      .replace('{{accessAction}}', openTools
        ? '<a class="btn-primary" href="/tools">Open Tools</a>'
        : `<button class="btn-primary" type="button" id="sign-in">${action}</button>`));
  }
  return send(req, res, status, 'application/json; charset=utf-8', JSON.stringify({ error: reason }));
}

async function handleConversationArchive(req, res, action) {
  setPrivateArchiveHeaders(res);
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.setHeader('Allow', 'GET, HEAD');
    return send(req, res, 405, 'text/plain; charset=utf-8', 'Method not allowed.');
  }

  // A normal top-level arrival may originate from a bookmark or an external link.
  // Never return assets to cross-site fetches, scripts or embedded documents.
  const site = req.headers['sec-fetch-site'];
  const navigation = req.headers['sec-fetch-mode'] === 'navigate' && req.headers['sec-fetch-dest'] === 'document';
  const isPage = action === 'page' || (!action && navigation);
  function rejectOrigin() {
    const destination = req.headers['sec-fetch-dest'];
    if (isPage && (!destination || destination === 'document')) {
      return accessResponse(req, res, 403, true, { reason: 'Open the archive from the Tools directory.', openTools: true });
    }
    return send(req, res, 403, 'text/plain; charset=utf-8', 'Same-origin request required.');
  }
  if ((site === 'cross-site' || site === 'same-site') && !navigation) {
    return rejectOrigin();
  }
  try {
    assertSameOriginRequest(req, { checkReadOrigin: true });
    const { claims } = await authenticateToolsRequest(req, { allowBearer: true });
    if (!claims?.sub || !isToolsAdminClaims(claims)) return await accessResponse(req, res, 403, isPage);
  } catch (err) {
    if (err.code === 'AUTH_ORIGIN_MISMATCH') return rejectOrigin();
    if (err.code === 'AUTH_UNAUTHORIZED' || err.statusCode === 401) return accessResponse(req, res, 401, isPage);
    return accessResponse(req, res, 503, isPage, { reason: 'Account verification is temporarily unavailable.' });
  }

  try {
    const head = req.method === 'HEAD';
    if (action === 'page') {
      res.setHeader('Content-Security-Policy', TOOL_POLICY);
      return send(req, res, 200, 'text/html; charset=utf-8', head ? undefined : await readFile(ASSETS.page, 'utf8'));
    }
    if (action === 'companion') {
      res.setHeader('Content-Disposition', 'attachment; filename="Conversation-Archive-Companion.zip"');
      return send(req, res, 200, 'application/zip', head ? undefined : await readFile(ASSETS.companion));
    }
    if (navigation) {
      res.setHeader('Location', '/tools/conversation-archive');
      return send(req, res, 302, 'text/plain; charset=utf-8', '');
    }
    const home = homeArchiveConfig();
    if (!home && process.env.HOME_ARCHIVE_MODE === 'home-only') throw Error('Home search unavailable.');
    const endpoints = [!home?.homeOnly && getArchiveFunctionOrigin(), home?.endpoint].filter(Boolean);
    const connectPolicy = "connect-src 'self'" + endpoints.map(url => ' ' + url).join('') + ';';
    res.setHeader('Content-Security-Policy', READER_POLICY + '; ' + connectPolicy);
    res.setHeader('X-Frame-Options', 'SAMEORIGIN');
    const reader = head ? undefined : await readFile(ASSETS.reader);
    const instrument = home || (process.env.VERCEL_ENV === 'production' && endpoints.length);
    return send(req, res, 200, 'text/html; charset=utf-8', instrument && reader ? await renderHomeReader(reader.toString(), home, connectPolicy) : reader);
  } catch {
    res.removeHeader('Content-Disposition');
    return accessResponse(req, res, 503, isPage, { reason: 'The archive reader is temporarily unavailable.' });
  }
}

module.exports = handleConversationArchive;
