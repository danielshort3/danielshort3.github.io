/*
  Tools account endpoints router: /api/tools/<endpoint>

  Consolidated into a single Serverless Function to avoid hitting Vercel Hobby plan limits.
*/
'use strict';

const { sendJson } = require('../_lib/tools-api');
const handleMe = require('../_lib/tools-endpoints/me');
const handleDashboard = require('../_lib/tools-endpoints/dashboard');
const handleState = require('../_lib/tools-endpoints/state');
const handleActivity = require('../_lib/tools-endpoints/activity');
const handleTranscribe = require('../_lib/tools-endpoints/transcribe');
const handleAuth = require('../_lib/tools-endpoints/auth');
const handleAwsStatus = require('../_lib/tools-endpoints/aws-status');
const handleWatermarkRemover = require('../_lib/tools-endpoints/watermark-remover');
const handleConversationArchive = require('../_lib/tools-endpoints/conversation-archive');

function getEndpointSegmentsFromRequest(req){
  // Vercel can preserve the visible URL without supplying a catch-all slug on
  // a rewrite from a different path. The document still uses its normal gate.
  const originalPath = String(req.url || '').split('?')[0];
  const rewrittenArchive = req.query?.__archiveReaderPage === '1' &&
    /^\/api\/tools\/(?:conversation-archive|\[\.\.\.slug\])\/?$/.test(originalPath);
  if (rewrittenArchive || /^\/tools\/conversation-archive(?:\.html)?\/?$/.test(originalPath)) {
    return ['conversation-archive', 'page'];
  }
  const querySlug = req.query && req.query.slug;
  if (Array.isArray(querySlug) || typeof querySlug === 'string') {
    const parts = Array.isArray(querySlug) ? querySlug : [querySlug];
    return parts.flatMap(value => String(value || '').split(/\/|%2f/i)).filter(Boolean);
  }
  try {
    const url = new URL(req.url, 'https://example.com');
    const match = url.pathname.match(/\/api\/tools\/(.+)$/);
    if (!match) return [];
    const raw = decodeURIComponent(match[1]);
    return raw.split('/').filter(Boolean);
  } catch {
    return [];
  }
}

module.exports = async (req, res) => {
  const segments = getEndpointSegmentsFromRequest(req);
  const endpoint = segments[0] || '';
  const rest = segments.slice(1);

  if (endpoint === 'me') return handleMe(req, res);
  if (endpoint === 'dashboard') return handleDashboard(req, res);
  if (endpoint === 'state') return handleState(req, res);
  if (endpoint === 'activity') return handleActivity(req, res);
  if (endpoint === 'transcribe') return handleTranscribe(req, res, rest);
  if (endpoint === 'auth') return handleAuth(req, res, rest);
  if (endpoint === 'aws-status' && rest.length === 0) return handleAwsStatus(req, res);
  if (endpoint === 'processing-usage' && rest.length === 0) {
    return require('../_lib/tools-endpoints/processing-usage')(req, res);
  }
  if (endpoint === 'opencode' && rest.length === 1 && rest[0] === 'launch') {
    return require('../_lib/tools-endpoints/opencode')(req, res);
  }
  if (endpoint === 'watermark-remover' && rest.length === 0) return handleWatermarkRemover(req, res);
  if (endpoint === 'conversation-archive') {
    if (rest.length === 0 || (rest.length === 1 && ['page', 'companion'].includes(rest[0]))) return handleConversationArchive(req, res, rest[0]);
    if (rest.length === 2 && rest[0] === 'cloud' && rest[1] === 'session') {
      return require('../_lib/archive-reader-cloud')(req, res);
    }
    if (rest.length === 2 && rest[0] === 'home' && rest[1] === 'session') {
      return require('../_lib/archive-reader-home').issueTicket(req, res);
    }
    if (rest.length === 2 && rest[0] === 'home' && rest[1] === 'usage') {
      return require('../_lib/archive-reader-usage').reportUsage(req, res);
    }
  }

  sendJson(res, 404, { ok: false, error: 'Not Found' });
};
