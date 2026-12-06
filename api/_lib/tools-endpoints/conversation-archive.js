'use strict';

const { readFile } = require('node:fs/promises');
const path = require('node:path');
const { isToolsAdminClaims } = require('../short-links');
const { assertSameOriginRequest, authenticateToolsRequest } = require('../tools-auth-session');
const { getArchiveFunctionOrigin } = require('../archive-reader-origin');
const setPrivateArchiveHeaders = require('../archive-reader-headers');

const ASSETS = {
  reader: path.join(__dirname, '../archive-reader/reader.html'),
  companion: path.join(__dirname, '../archive-reader/companion.zip'),
  access: path.join(__dirname, '../archive-reader/access.html')
};
const READER_POLICY = [
  "default-src 'none'", "script-src 'unsafe-inline'", "style-src 'unsafe-inline'",
  'font-src data:', 'img-src data: blob:', 'media-src blob:',
  'frame-src blob:', 'object-src blob:',
  "form-action 'none'", "base-uri 'none'", "frame-ancestors 'none'"
].join('; ');
const ACCESS_POLICY = [
  "default-src 'none'", "script-src 'self'", "style-src 'unsafe-inline'",
  "font-src 'self'", "img-src 'self'", "connect-src 'self'",
  "form-action 'none'", "base-uri 'none'", "frame-ancestors 'none'"
].join('; ');

function send(req, res, status, mime, body) {
  res.statusCode = status;
  res.setHeader('Content-Type', mime);
  res.end(req.method === 'HEAD' ? undefined : body);
}

async function deny(req, res, status, isPage) {
  const reason = status === 401 ? 'Sign in with your administrator account to open the archive.' : 'An administrator account is required to open the archive.';
  if (req.method === 'GET' && isPage && /text\/html/i.test(req.headers.accept || '')) {
    const template = await readFile(ASSETS.access, 'utf8');
    res.setHeader('Content-Security-Policy', ACCESS_POLICY);
    return send(req, res, status, 'text/html; charset=utf-8', template
      .replace('{{status}}', String(status))
      .replace('{{reason}}', reason)
      .replace('{{action}}', status === 401 ? 'Sign in' : 'Switch account'));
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
  if ((site === 'cross-site' || site === 'same-site') && !navigation) {
    return send(req, res, 403, 'text/plain; charset=utf-8', 'Same-origin request required.');
  }
  try {
    assertSameOriginRequest(req, { checkReadOrigin: true });
    const { claims } = await authenticateToolsRequest(req, { allowBearer: true });
    if (!claims?.sub || !isToolsAdminClaims(claims)) return await deny(req, res, 403, !action);
  } catch (err) {
    if (err.code === 'AUTH_ORIGIN_MISMATCH') return send(req, res, 403, 'text/plain; charset=utf-8', 'Same-origin request required.');
    if (err.code === 'AUTH_UNAUTHORIZED' || err.statusCode === 401) return deny(req, res, 401, !action);
    return send(req, res, 503, 'text/plain; charset=utf-8', 'Account verification is temporarily unavailable.');
  }

  const download = action === 'companion';
  if (download) {
    res.setHeader('Content-Disposition', 'attachment; filename="Conversation-Archive-Companion.zip"');
  } else {
    const functionOrigin = getArchiveFunctionOrigin();
    res.setHeader('Content-Security-Policy', READER_POLICY + "; connect-src 'self'" + (functionOrigin ? ' ' + functionOrigin : '') + ';');
  }
  try {
    const body = req.method === 'HEAD' ? undefined : await readFile(download ? ASSETS.companion : ASSETS.reader);
    return send(req, res, 200, download ? 'application/zip' : 'text/html; charset=utf-8', body);
  } catch {
    res.removeHeader('Content-Disposition');
    return send(req, res, 503, 'text/plain; charset=utf-8', 'The archive reader is temporarily unavailable.');
  }
}

module.exports = handleConversationArchive;
