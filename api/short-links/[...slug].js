/*
  Short-link detail, health, click history, sets, and tests share one Vercel Function.
*/
'use strict';

const { serializeLink, buildLinkPatch, nextLinkTimestamp } = require('../_lib/short-links-management');

const { deleteLink, getLinkWithLegacyFallback, isSlugConflictError, updateLink } = require('../_lib/short-links-store');
const {
  authorizeAdminRequest,
  sendJson,
  readJson,
  normalizeSlug,
  getRequestBaseUrl
} = require('../_lib/short-links');

function decodeRequestValue(value){
  return decodeURIComponent(String(value || ''));
}

function getSlugFromRequest(req){
  // Derive routing from the URL before consulting Vercel's path parameters so a
  // user-supplied ?slug= or ?setId= cannot change the selected endpoint.
  const url = new URL(req.url || '', getRequestBaseUrl(req));
  const match = url.pathname.match(/\/api\/short-links\/(.+)$/);
  if (match) return decodeRequestValue(match[1]).replace(/\/+$/, '');
  const querySlug = req.query && req.query.slug;
  if (Array.isArray(querySlug)) return decodeRequestValue(querySlug.join('/'));
  if (typeof querySlug === 'string') return decodeRequestValue(querySlug);
  return '';
}


module.exports = async (req, res) => {
  let requestSlug;
  try {
    requestSlug = getSlugFromRequest(req);
  } catch {
    sendJson(res, 400, { ok: false, error: 'Invalid short-link route.' });
    return;
  }
  const parts = requestSlug.split('/').filter(Boolean);
  req.query = { ...req.query, slug: parts };

  if (requestSlug === 'health') {
    delete req.query.slug;
    return require('../_lib/short-links-endpoints/health')(req, res);
  }
  if (requestSlug === 'sets' || requestSlug.startsWith('sets/')) {
    delete req.query.slug;
    req.query.setId = parts.length > 1 ? parts.slice(1) : ['__collection__'];
    return require('../_lib/short-links-endpoints/sets')(req, res);
  }
  if (parts[0] === '_resumes') {
    const tail = parts.slice(1);
    return require('../_lib/short-links-endpoints/resumes')(req, res, tail[0] === '__collection__' && tail.length === 1 ? [] : tail);
  }
  if (parts[0] === '_applications') {
    const tail = parts.slice(1);
    return require('../_lib/short-links-endpoints/applications')(req, res, tail.length === 1 && tail[0] === '__collection__' ? [] : tail);
  }
  if (requestSlug.startsWith('clicks/')) {
    req.query.slug = parts.slice(1);
    return require('../_lib/short-links-endpoints/clicks')(req, res);
  }
  if (requestSlug.startsWith('test/')) {
    const testSlug = requestSlug.slice('test/'.length);
    req.query.slug = parts.slice(1);
    const testHandler = require('../_lib/short-links-test');
    await testHandler(req, res, { slug: testSlug });
    return;
  }

  if (!await authorizeAdminRequest(req, res)) return;

  const slug = normalizeSlug(requestSlug);
  if (!slug) {
    sendJson(res, 400, { ok: false, error: 'Invalid slug' });
    return;
  }

  if (req.method === 'GET') {
    let link;
    try {
      link = await getLinkWithLegacyFallback(slug);
    } catch (err) {
      if (err.code === 'DDB_ENV_MISSING') {
        sendJson(res, 503, { ok: false, error: err.message });
        return;
      }
      sendJson(res, 502, { ok: false, error: 'DynamoDB backend unavailable' });
      return;
    }

    if (!link) {
      sendJson(res, 404, { ok: false, error: 'Not Found' });
      return;
    }

    sendJson(res, 200, { ok: true, link: serializeLink(link, slug, '') });
    return;
  }

  if (req.method === 'PATCH') {
    let body;
    try {
      body = await readJson(req);
    } catch {
      sendJson(res, 400, { ok: false, error: 'Invalid JSON body' });
      return;
    }

    let updated;
    let now;
    try {
      const current = await getLinkWithLegacyFallback(slug);
      if (!current) {
        sendJson(res, 404, { ok: false, error: 'Not Found' });
        return;
      }
      now = nextLinkTimestamp(current);
      if (body?.target != null) {
        const { catalogForRequest } = require('../_lib/short-links-destinations');
        Object.assign(body, await catalogForRequest().resolve(body.target, undefined, body));
      }
      const patch = buildLinkPatch(body, current, now);
      updated = await updateLink({
        slug: current.slug, patch, updatedAt: now, expectedUpdatedAt: current.updatedAt ?? null
      });
    } catch (err) {
      if (err.code === 'DDB_ENV_MISSING') {
        sendJson(res, 503, { ok: false, error: err.message });
        return;
      }
      if (err.name === 'ConditionalCheckFailedException') {
        sendJson(res, 409, { ok: false, error: 'This link changed. Reload it and try again.' });
        return;
      }
      if (err.statusCode === 400 || err.statusCode === 409 || err.statusCode === 503) {
        sendJson(res, err.statusCode, { ok: false, error: err.message });
        return;
      }
      sendJson(res, 502, { ok: false, error: 'DynamoDB backend unavailable' });
      return;
    }

    sendJson(res, 200, {
      ok: true,
      link: serializeLink(updated, slug, now)
    });
    return;
  }

  if (req.method === 'DELETE') {
    let body;
    try {
      body = req.body === '' || (req.body === undefined && typeof req.on !== 'function') ? {} : await readJson(req);
    } catch (error) {
      return sendJson(res, error.statusCode || 400, { ok: false, error: 'Invalid deletion request body.' });
    }
    if (!body || typeof body !== 'object' || Array.isArray(body) ||
        Object.keys(body).some(key => key !== 'expectedUpdatedAt') ||
        (Object.hasOwn(body, 'expectedUpdatedAt') && (typeof body.expectedUpdatedAt !== 'string' || body.expectedUpdatedAt.length > 128))) {
      return sendJson(res, 400, { ok: false, error: 'Invalid link version for deletion.' });
    }
    try {
      await deleteLink(slug, body.expectedUpdatedAt);
    } catch (err) {
      if (err.code === 'DDB_ENV_MISSING') {
        sendJson(res, 503, { ok: false, error: err.message });
        return;
      }
      if (body.expectedUpdatedAt !== undefined && (isSlugConflictError(err) || err.name === 'ConditionalCheckFailedException')) {
        return sendJson(res, 409, { ok: false, error: 'This link changed or was removed. Refresh it before deleting.' });
      }
      sendJson(res, 502, { ok: false, error: 'DynamoDB backend unavailable' });
      return;
    }

    sendJson(res, 200, { ok: true });
    return;
  }

  res.statusCode = 405;
  res.setHeader('Allow', 'GET, PATCH, DELETE');
  sendJson(res, 405, { ok: false, error: 'Method Not Allowed' });
};
